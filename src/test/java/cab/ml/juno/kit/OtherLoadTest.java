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

import java.util.List;

import org.junit.jupiter.api.Test;

/** What other programs used, in words, per probe and over a run; only amounts with a reading are said. */
class OtherLoadTest {

	@Test
	void everyAmountWithAReadingIsSaid() {
		assertThat(OtherLoad.amounts(0.123, new OtherLoad(4, 616, 14848), false))
				.isEqualTo("used 12.3% of the CPU and 4% of the GPU, and held 616 MiB of GPU memory and 14.5 GiB of RAM");
		assertThat(OtherLoad.amounts(0.054, new OtherLoad(-1, -1, 2048), true))
				.isEqualTo("used 5.4% of the CPU, and held up to 2.0 GiB of RAM");
		assertThat(OtherLoad.amounts(0.0, OtherLoad.NONE, false)).isEqualTo("used 0.0% of the CPU");
		assertThat(OtherLoad.gpuAmounts(new OtherLoad(4, 616, 14848))).isEqualTo("4% of the GPU, 616 MiB of GPU memory");
		assertThat(OtherLoad.gpuAmounts(OtherLoad.NONE)).isEmpty();
	}

	@Test
	void theMedianIgnoresOneHighSampleAndNoSamplesIsNoReading() {
		assertThat(LoadSampler.median(List.of(600L, 3200L, 610L, 620L))).isEqualTo(620);
		assertThat(LoadSampler.median(List.of())).isEqualTo(-1);
	}

	/** CPU and GPU are means weighted by each probe's time; memory is the largest probe's median. */
	@Test
	void overARunCpuAndGpuAreTimeWeightedAndMemoryIsTheLargest() {
		List<ProbeOutcome> done = List.of(
				new ProbeOutcome("a", ProbeOutcome.PASS, 30_000, 1, "", 0.10, 0, false, new OtherLoad(2, 600, 14000)),
				new ProbeOutcome("b", ProbeOutcome.PASS, 10_000, 1, "", 0.30, 900, true, new OtherLoad(10, 640, 15360)),
				new ProbeOutcome("c", ProbeOutcome.ERROR, 0, 0, "model x: gone", 0, 0, false));
		assertThat(RunSummary.otherLoad(done)).isEqualTo("other programs used 15.0% of the CPU and 4% of the GPU, and"
				+ " held up to 640 MiB of GPU memory and 15.0 GiB of RAM, while the probes ran");
		assertThat(RunSummary.otherLoad(List.of(done.get(2)))).isEmpty();
	}
}
