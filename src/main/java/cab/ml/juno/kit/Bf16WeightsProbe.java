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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * BF16 weights: an F16 model copied with its weights in BF16 ({@link Bf16Copy}), both files scored on the quality text
 * by the same backend ({@code device}: {@code cpu}, the default, or {@code gpu}). BF16 keeps 8 of FP16's 11 significant
 * bits, so the BF16 mean NLL may be at most 1.01x the F16 one. The share of positions where the two argmax agree is
 * recorded. TinyLlama's F16 weights fit BF16 exactly, so there the two scores are equal. The copy, as large as the
 * model, goes to the temporary directory and is deleted once scored.
 */
final class Bf16WeightsProbe implements KitProbe {

	static final double MAX_RATIO = 1.01;

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		int tokens = KitProbe.intArg(args, "tokens", 2048);
		String heap = args.getOrDefault("childHeap", "6g");
		List<String> props = "gpu".equals(args.get("device"))
				? List.of("-D" + QualityRunMain.GPU_PROPERTY + "=true")
				: List.of();
		Path dir = Files.createTempDirectory("juno-kit-bf16");
		Path copy = dir.resolve("model-bf16.gguf");
		try {
			int tensors = Bf16Copy.write(model, copy);
			QualityProbe.Score f16 = QualityProbe.score(model.toString(), tokens, heap, props, "F16");
			QualityProbe.Score bf16 = QualityProbe.score(copy.toString(), tokens, heap, props, "BF16");
			return report(id, tokens, tensors, f16, bf16);
		} finally {
			Files.deleteIfExists(copy);
			Files.deleteIfExists(dir);
		}
	}

	static ProbeReport report(String id, int tokens, int tensors, QualityProbe.Score f16, QualityProbe.Score bf16) {
		int positions = Math.min(QualityProbe.ARGMAX_POSITIONS, tokens);
		int agree = 0;
		for (int t = 0; t < positions; t++)
			if (f16.argmax()[t] == bf16.argmax()[t])
				agree++;
		double ratio = bf16.meanNll() / f16.meanNll();
		List<ProbeReport.Check> checks = List.of(
				new ProbeReport.Check("the copy holds BF16 tensors", tensors > 0, tensors + " tensors rewritten"),
				new ProbeReport.Check("BF16 NLL at most 1.01x the F16 NLL", ratio <= MAX_RATIO, String.format(
						Locale.ROOT, "ratio %.5f (%.5f over %.5f)", ratio, bf16.meanNll(), f16.meanNll())));
		List<ProbeReport.Reading> readings = List.of(
				new ProbeReport.Reading("mean NLL, F16", "nats", KitProbe.one(f16.meanNll()), false, false),
				new ProbeReport.Reading("mean NLL, BF16", "nats", KitProbe.one(bf16.meanNll()), false, false),
				new ProbeReport.Reading("argmax agreement, first " + positions + " positions", "%",
						KitProbe.one(100.0 * agree / positions), true, false));
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("tokens", tokens);
		facts.put("kernels", bf16.kernels());
		facts.put("f16Seconds", f16.seconds());
		facts.put("bf16Seconds", bf16.seconds());
		return new ProbeReport(id, ProbeKind.CHECK, checks.stream().allMatch(ProbeReport.Check::passed), checks,
				readings, facts);
	}
}
