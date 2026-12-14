/*
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package cab.ml.juno.kit;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import cab.ml.juno.node.BatchForwardRequest;
import cab.ml.juno.node.CpuMatVec;
import cab.ml.juno.node.ForwardPassHandler;
import cab.ml.juno.node.ForwardPassHandlerLoader;
import cab.ml.juno.node.ForwardRequest;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.ShardContext;
import cab.ml.juno.node.WeightMapping;
import cab.ml.juno.tokenizer.GgufTokenizer;

/**
 * One load for {@link MappedLoadProbe}: {@code MappedLoadRunMain <model> <tokens> <generated>}, the handler on the CPU
 * backend, weights held as this JVM's {@code juno.mmapWeights} says. Times the handler's load, then prefills the first
 * {@code tokens} tokens of the quality text and decodes {@code generated} tokens greedily. Prints one line after
 * {@link #PREFIX}: the mode, the load and first-token times, the process's resident, private (anonymous) and
 * file-backed memory after load and after the first token (Linux {@code /proc/self/status}; -1 elsewhere), and the
 * greedy token ids.
 */
public final class MappedLoadRunMain {

	static final String PREFIX = "JUNO-KIT-MAPPED-LOAD ";

	private MappedLoadRunMain() {
	}

	public static void main(String[] args) throws Exception {
		Path model = Path.of(args[0]);
		int tokens = Integer.parseInt(args[1]);
		int generated = Integer.parseInt(args[2]);
		ShardContext ctx;
		int[] ids;
		try (GgufReader r = GgufReader.open(model)) {
			LlamaConfig c = LlamaConfig.from(r);
			ctx = new ShardContext("n0", 0, c.numLayers(), true, true, c.vocabSize(), c.hiddenDim(), c.numHeads());
			ids = GgufTokenizer.load(r).encode(QualityProbe.text());
		}
		int[] prompt = Arrays.copyOf(ids, Math.min(tokens, ids.length));
		long t0 = System.nanoTime();
		ForwardPassHandler handler = ForwardPassHandlerLoader.load(model, ctx, CpuMatVec.INSTANCE);
		long t1 = System.nanoTime();
		long[] afterLoad = memory();

		String session = "mapped-load";
		handler.reserveKv(session, prompt.length + generated);
		float[] logits = handler.forwardBatch(BatchForwardRequest.withTokens(session, prompt, 0), ctx).lastLogits();
		long t2 = System.nanoTime();
		long[] afterFirst = memory();
		int[] out = new int[generated];
		for (int i = 0; i < generated; i++) {
			out[i] = argmax(logits);
			if (i + 1 < generated)
				logits = handler.forward(ForwardRequest.withTokens(session, new int[] { out[i] }, prompt.length + i),
						ctx).logits();
		}
		handler.evict(session);

		Map<String, Object> line = new LinkedHashMap<>();
		line.put("mode", WeightMapping.configured().flagValue());
		line.put("mapped", WeightMapping.enabled());
		line.put("loadMs", (t1 - t0) / 1_000_000.0);
		line.put("firstTokenMs", (t2 - t1) / 1_000_000.0);
		line.put("rssAfterLoadKiB", afterLoad[0]);
		line.put("anonAfterLoadKiB", afterLoad[1]);
		line.put("rssAfterFirstKiB", afterFirst[0]);
		line.put("anonAfterFirstKiB", afterFirst[1]);
		line.put("fileAfterFirstKiB", afterFirst[2]);
		line.put("tokens", out);
		System.out.println(PREFIX + Json.MAPPER.writer()
				.without(com.fasterxml.jackson.databind.SerializationFeature.INDENT_OUTPUT).writeValueAsString(line));
		System.exit(0);
	}

	/** {@code {VmRSS, RssAnon, RssFile}} in KiB from {@code /proc/self/status}; each -1 where it cannot be read. */
	static long[] memory() {
		long[] m = { -1, -1, -1 };
		try {
			for (String l : Files.readAllLines(Path.of("/proc/self/status")))
				parseStatusLine(l, m);
		} catch (IOException | RuntimeException e) {
			// not Linux: no reading
		}
		return m;
	}

	static void parseStatusLine(String line, long[] m) {
		String[] f = line.trim().split("\\s+");
		if (f.length < 2)
			return;
		int i = switch (f[0]) {
		case "VmRSS:" -> 0;
		case "RssAnon:" -> 1;
		case "RssFile:" -> 2;
		default -> -1;
		};
		if (i >= 0)
			m[i] = Long.parseLong(f[1]);
	}

	private static int argmax(float[] a) {
		int best = 0;
		for (int i = 1; i < a.length; i++)
			if (a[i] > a[best])
				best = i;
		return best;
	}
}
