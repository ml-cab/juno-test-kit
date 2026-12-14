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

import org.junit.jupiter.api.Test;

class GpuQualityProbeTest {

	private static QualityProbe.Score score(double nll, int[] argmax) {
		return new QualityProbe.Score(nll, argmax, 1.0, "k", "kv", null);
	}

	@Test
	void aCudaNllWithinOnePercentOfTheCpusPasses() {
		ProbeReport r = GpuQualityProbe.report("gpu.quality.m", 4, score(2.02, new int[] { 1, 2, 3, 4 }),
				score(2.00, new int[] { 1, 2, 9, 4 }));
		assertThat(r.passed()).isTrue();
		assertThat(r.checks()).singleElement().satisfies(c -> {
			assertThat(c.name()).isEqualTo("CUDA NLL at most 1.01x the CPU float-activation NLL");
			assertThat(c.detail()).isEqualTo("ratio 1.01000 (2.02000 over 2.00000)");
		});
		assertThat(r.readings().get(2).name()).isEqualTo("argmax agreement, first 4 positions");
		assertThat(r.readings().get(2).values()).containsExactly(75.0);
	}

	@Test
	void aCudaNllMoreThanOnePercentAboveFails() {
		ProbeReport r = GpuQualityProbe.report("gpu.quality.m", 2, score(2.03, new int[] { 1, 2 }),
				score(2.00, new int[] { 1, 2 }));
		assertThat(r.passed()).isFalse();
		assertThat(r.checks().get(0).passed()).isFalse();
	}
}
