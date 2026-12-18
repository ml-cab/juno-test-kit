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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.RerankEncoder;
import cab.ml.juno.tokenizer.UnigramTokenizer;

/**
 * The rerank gate's measurement (maintainer tool): 20 query/document pairs (the query "How does Juno serve
 * embeddings?" with 175-word slices of {@code fixtures/embeddings/corpus-long-2048.txt}, 5351 tokens on
 * bge-reranker-base), scored in process with Juno's default threads after one load; prints the load time and each
 * round's wall time. The gate: every warm round at most 6 s on the dev host.
 * <pre>
 * java --add-modules jdk.incubator.vector -Xms3g -Xmx3g \
 *      -cp ../juno/juno-player/target/juno-player-VERSION-shaded.jar \
 *      scripts/embeddings/RerankGate.java ~/.cache/juno/models/bge-reranker-base-Q8_0.gguf \
 *      fixtures/embeddings/corpus-long-2048.txt [rounds]
 * </pre>
 */
public class RerankGate {
	public static void main(String[] a) throws Exception {
		Path model = Path.of(a[0]);
		String[] words = Files.readString(Path.of(a[1])).split("\\s+");
		int rounds = a.length > 2 ? Integer.parseInt(a[2]) : 5;
		UnigramTokenizer tok;
		try (GgufReader r = GgufReader.open(model)) {
			tok = UnigramTokenizer.load(r);
		}
		List<int[]> pairs = new ArrayList<>();
		int tokens = 0;
		for (int i = 0; i < 20; i++) {
			StringBuilder d = new StringBuilder();
			for (int w = i * 20; w < i * 20 + 175; w++)
				d.append(w > i * 20 ? " " : "").append(words[w]);
			int[] p = tok.encodePair("How does Juno serve embeddings?", d.toString());
			pairs.add(p);
			tokens += p.length;
		}
		long l0 = System.nanoTime();
		RerankEncoder rr = RerankEncoder.load(model);
		System.out.printf("load %.2f s; %d pairs, %d tokens%n", (System.nanoTime() - l0) / 1e9, pairs.size(), tokens);
		for (int k = 0; k < rounds; k++) {
			long t0 = System.nanoTime();
			float[] s = rr.score(pairs);
			double sec = (System.nanoTime() - t0) / 1e9;
			System.out.printf("round %d: %.3f s (%.0f t/s) first score %.4f%n", k + 1, sec, tokens / sec, s[0]);
		}
	}
}
