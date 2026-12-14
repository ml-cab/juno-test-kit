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

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * The model-quality NLL test of {@link QualityProbe} with the handler on CUDA against the CPU: the same text, the
 * same verify path, once in a JVM whose handler loads on CUDA device 0 ({@link QualityRunMain} with
 * {@value QualityRunMain#GPU_PROPERTY}), its weights uploaded as {@code --mmq auto} uploads them (packed for the fused
 * kernels where the format has them, FP16 otherwise), and once on the CPU's float-activation kernels. The CUDA mean NLL
 * may be at most 1.01x the CPU one, the bar the CPU integer kernels meet against the same reference: both round each
 * matmul's input to 8 bits. The share of the first 512 positions where the two argmax agree is recorded.
 */
final class GpuQualityProbe implements KitProbe {

	static final double MAX_RATIO = 1.01;

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		String model = args.get("model");
		int tokens = KitProbe.intArg(args, "tokens", 2048);
		String heap = args.getOrDefault("childHeap", "4g");
		QualityProbe.Score cuda = QualityProbe.score(model, tokens, heap,
				List.of("-D" + QualityRunMain.GPU_PROPERTY + "=true"), "CUDA");
		QualityProbe.Score cpu = QualityProbe.score(model, tokens, heap, List.of("-Djuno.cpu.integerKernels=false"),
				"CPU float-activation kernels");
		return report(id, tokens, cuda, cpu);
	}

	/** The report of one run: the CUDA and CPU scores of the same {@code tokens}. */
	static ProbeReport report(String id, int tokens, QualityProbe.Score cuda, QualityProbe.Score cpu) {
		int positions = Math.min(QualityProbe.ARGMAX_POSITIONS, tokens);
		int agree = 0;
		for (int t = 0; t < positions; t++)
			if (cuda.argmax()[t] == cpu.argmax()[t])
				agree++;
		double ratio = cuda.meanNll() / cpu.meanNll();
		List<ProbeReport.Reading> readings = List.of(
				new ProbeReport.Reading("mean NLL, CUDA", "nats", List.of(cuda.meanNll()), false, false),
				new ProbeReport.Reading("mean NLL, CPU float-activation kernels", "nats", List.of(cpu.meanNll()), false,
						false),
				new ProbeReport.Reading("argmax agreement, first " + positions + " positions", "%",
						List.of(100.0 * agree / positions), true, false));
		ProbeReport.Check check = new ProbeReport.Check("CUDA NLL at most 1.01x the CPU float-activation NLL",
				ratio <= MAX_RATIO, String.format(Locale.ROOT, "ratio %.5f (%.5f over %.5f)", ratio, cuda.meanNll(),
						cpu.meanNll()));
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("tokens", tokens);
		facts.put("cudaSeconds", cuda.seconds());
		facts.put("cpuSeconds", cpu.seconds());
		facts.put("cudaRunKernels", cuda.kernels());
		facts.put("cpuRunKernels", cpu.kernels());
		return new ProbeReport(id, ProbeKind.CHECK, check.passed(), List.of(check), readings, facts);
	}
}
