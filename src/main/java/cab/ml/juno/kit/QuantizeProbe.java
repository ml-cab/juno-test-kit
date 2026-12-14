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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * {@code ./juno quantize} end to end on an F16 model, CPU: the source's mean NLL over the quality text first, then
 * for each target format the command's own entry point ({@code QuantizeMain}) in a JVM of its own, the output loaded
 * and scored the same way ({@link QualityRunMain}), and its mean NLL held to the source's plus the format's bound
 * ({@link #BOUNDS}). Each output is deleted once scored. {@code types} (comma-separated) narrows the formats.
 */
final class QuantizeProbe implements KitProbe {

	/**
	 * Largest mean-NLL increase over the F16 source per format, in nats, over 2048 tokens of TinyLlama 1.1B Chat:
	 * 1.25 times the increase a published file of the same uniform format shows on the same tokens, plus 0.01 for the
	 * reading's noise (formats one level apart read about 0.005 apart). Q4_1 and Q5_1 take Q4_0's and Q5_0's; Q2_K,
	 * which has no uniform published file, twice the published Q2_K file's (mostly Q3_K) plus 0.01.
	 */
	static final Map<String, Double> BOUNDS = bounds();

	private static Map<String, Double> bounds() {
		Map<String, Double> m = new LinkedHashMap<>();
		m.put("Q8_0", 0.010);
		m.put("Q6_K", 0.016);
		m.put("Q5_1", 0.016);
		m.put("Q5_K", 0.027);
		m.put("Q5_0", 0.016);
		m.put("Q4_1", 0.091);
		m.put("Q4_K", 0.102);
		m.put("Q4_0", 0.091);
		m.put("Q3_K", 0.475);
		m.put("Q2_K", 1.041);
		return java.util.Collections.unmodifiableMap(m);
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		String model = args.get("model");
		int tokens = KitProbe.intArg(args, "tokens", 2048);
		String heap = args.getOrDefault("childHeap", "6g");
		List<String> types = args.containsKey("types") ? List.of(args.get("types").split(","))
				: List.copyOf(BOUNDS.keySet());
		QualityProbe.Score source = QualityProbe.score(model, tokens, heap, List.of(), "source");
		List<ProbeReport.Check> checks = new ArrayList<>();
		List<ProbeReport.Reading> readings = new ArrayList<>();
		readings.add(new ProbeReport.Reading("mean NLL, source", "nats", KitProbe.one(source.meanNll()), false, false));
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("tokens", tokens);
		facts.put("sourceSeconds", source.seconds());
		Path dir = Files.createTempDirectory("juno-kit-quantize");
		try {
			for (String raw : types) {
				String type = raw.strip().toUpperCase(Locale.ROOT);
				double bound = BOUNDS.getOrDefault(type, Double.NaN);
				String name = type + ": quantize exits 0, the output loads, mean NLL at most "
						+ String.format(Locale.ROOT, "%.3f", bound) + " nats over the source";
				Path out = dir.resolve("quantized-" + type + ".gguf");
				long t0 = System.nanoTime();
				Run q = quantize(model, type, out, heap);
				facts.put(type + ".quantizeSeconds", (System.nanoTime() - t0) / 1e9);
				if (q.exit() != 0 || !Files.isRegularFile(out)) {
					checks.add(new ProbeReport.Check(name, false, "quantize exited " + q.exit() + ": " + q.tail()));
					continue;
				}
				facts.put(type + ".bytes", Files.size(out));
				try {
					QualityProbe.Score s = QualityProbe.score(out.toString(), tokens, heap, List.of(), type);
					double delta = s.meanNll() - source.meanNll();
					readings.add(new ProbeReport.Reading("mean NLL, " + type, "nats", KitProbe.one(s.meanNll()), false,
							false));
					facts.put(type + ".scoreSeconds", s.seconds());
					checks.add(new ProbeReport.Check(name, delta <= bound, String.format(Locale.ROOT,
							"%.5f - %.5f = %+.5f nats (bound %.3f)", s.meanNll(), source.meanNll(), delta, bound)));
				} catch (IOException e) {
					checks.add(new ProbeReport.Check(name, false, "the output did not score: " + e.getMessage()));
				} finally {
					Files.deleteIfExists(out);
				}
			}
		} finally {
			try (var left = Files.list(dir)) {
				for (Path p : left.toList())
					Files.deleteIfExists(p);
			}
			Files.deleteIfExists(dir);
		}
		boolean passed = !checks.isEmpty() && checks.stream().allMatch(ProbeReport.Check::passed);
		return new ProbeReport(id, ProbeKind.CHECK, passed, checks, readings, facts);
	}

	private record Run(int exit, String tail) {
	}

	/** {@code QuantizeMain} in a JVM of its own, as the launcher runs it. */
	private static Run quantize(String model, String type, Path out, String heap)
			throws IOException, InterruptedException {
		List<String> cmd = JvmLauncher.command(heap, false, List.of(), "cab.ml.juno.player.QuantizeMain",
				List.of("--model-path", model, "--type", type, "--output", out.toString()));
		Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
		p.getOutputStream().close();
		String text = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
		if (!p.waitFor(1, TimeUnit.HOURS)) {
			p.destroyForcibly();
			return new Run(-1, "timed out");
		}
		System.out.println("== quantize " + type + " (exit " + p.exitValue() + ")\n" + text);
		String[] lines = text.strip().split("\n");
		return new Run(p.exitValue(), lines[lines.length - 1]);
	}
}
