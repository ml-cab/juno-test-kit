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

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The weight budget probe's verdicts on canned engine logs, and one run on the synthetic model without a GPU. */
class WeightBudgetProbeTest {

	private static final String BUDGET = "Llama: weight upload budget 2076 MiB for 16 of 16 layers and the output projection";
	private static final String NOTICE = "Llama: weights expanded to FP16 on the CUDA device, 2.0 bytes per weight: Q4_1";

	private static List<Boolean> verdicts(WeightBudgetProbe.Load load, String expanded) {
		return WeightBudgetProbe.checks(load, expanded).stream().map(ProbeReport.Check::passed).toList();
	}

	@Test
	void anAnnouncedFormatCountedAtItsDeviceSizePasses() {
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, BUDGET), List.of(), 2078, 512), "Q4_1"))
				.containsExactly(true, true, true, true);
	}

	/** A Q4_1 file budgeted at its file size, about a third of what it then holds. */
	@Test
	void aBudgetOffByMoreThanFivePercentFails() {
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, BUDGET), List.of(), 2186, 512), "Q4_1"))
				.containsExactly(true, false, true, true);
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, BUDGET), List.of(), 1976, 512), "Q4_1"))
				.containsExactly(true, false, true, true);
	}

	@Test
	void theNoticeIsWantedOnceAndOnlyForAnExpandedFormat() {
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(BUDGET), List.of(), 2078, 512), "Q4_1").get(2)).isFalse();
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, NOTICE, BUDGET), List.of(), 2078, 512), "Q4_1")
				.get(2)).isFalse();
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, BUDGET), List.of(), 2078, 512), "IQ4_XS").get(2))
				.isFalse();
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(NOTICE, BUDGET), List.of(), 2078, 512), "").get(2))
				.isFalse();
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(BUDGET), List.of(), 2078, 512), "").get(2)).isTrue();
	}

	@Test
	void aPrefillThatFellBackForMemoryFails() {
		assertThat(verdicts(new WeightBudgetProbe.Load(List.of(BUDGET),
				List.of("Llama: out of device memory in the prefill-window device region"), 2078, 512), "").get(3))
				.isFalse();
	}

	/** Windows and containers give no device memory per process: the reading is missing, not wrong. */
	@Test
	void withoutADeviceReadingTheRatioIsNotJudged() {
		List<ProbeReport.Check> checks = WeightBudgetProbe.checks(new WeightBudgetProbe.Load(List.of(BUDGET), List.of(), 0,
				512), "");
		assertThat(checks.get(1).passed()).isTrue();
		assertThat(checks.get(1).detail()).contains("no device memory reading");
	}

	@Test
	void offTheGpuTheProbeSaysNoWeightsWereUploaded(@TempDir Path dir) throws Exception {
		ProbeReport r = new WeightBudgetProbe().run("gpu.weight-budget.synthetic",
				Map.of("model", SyntheticGguf.write(dir).toString(), "nPrompt", "16", "gpu", "false"));
		assertThat(r.passed()).isFalse();
		assertThat(r.checks().get(0).detail()).contains("no weights were uploaded");
		assertThat(r.checks().get(3).passed()).isTrue();
		assertThat(r.facts()).containsEntry("promptTokens", 16);
	}
}
