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
import static org.assertj.core.api.Assertions.within;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;

class EstimatorTest {

	private static Probe probe(String id, int cost) {
		return new Probe(id, id, ProbeKind.READING, Set.of("quick"), Requirements.cpu(0), List.of(), cost, 1,
				"EnvProbe", Map.of(), 600, "1g");
	}

	@Test
	void scaleIsTheCalibrationReadingOverTheReferenceHostsAndIsClamped() {
		assertThat(Estimator.scale(150, 100)).isCloseTo(1.5, within(1e-9));
		assertThat(Estimator.scale(1, 100)).isEqualTo(Estimator.MIN_SCALE);
		assertThat(Estimator.scale(100_000, 100)).isEqualTo(Estimator.MAX_SCALE);
		assertThat(Estimator.scale(0, 100)).isEqualTo(1.0);
	}

	@Test
	void estimateIsTheScaledReferenceCostsPlusDownloadTimeAsARange() {
		Estimator.Range r = Estimator.estimate(List.of(probe("a", 100), probe("b", 200)), 1.5, 1_000_000_000L,
				100_000_000.0);
		assertThat(r.point()).isEqualTo(Duration.ofSeconds(460));
		assertThat(r.low().getSeconds()).isEqualTo(Math.round(460 * Estimator.LOW));
		assertThat(r.high().getSeconds()).isEqualTo(Math.round(460 * Estimator.HIGH));
	}

	@Test
	void noDownloadRateMeansNoDownloadTermRatherThanADivisionByZero() {
		Estimator.Range r = Estimator.estimate(List.of(probe("a", 100)), 1.0, 5_000_000L, 0);
		assertThat(r.point()).isEqualTo(Duration.ofSeconds(100));
	}

	private static Probe gpuProbe(String id, int cost) {
		return new Probe(id, id, ProbeKind.READING, Set.of("quick"), Requirements.gpu(0), List.of(), cost, 1,
				"EnvProbe", Map.of(), 600, "1g");
	}

	private static Estimator.Finished took(Probe p, int seconds, int attempts) {
		return new Estimator.Finished(p, Duration.ofSeconds(seconds), attempts);
	}

	@Test
	void withNothingFinishedTheRemainingTimeIsTheCalibratedEstimate() {
		Estimator.Range r = Estimator.remaining(List.of(), List.of(probe("a", 100), gpuProbe("g", 50)), 2.0);
		assertThat(r.point()).isEqualTo(Duration.ofSeconds(300));
	}

	/** The calibration keeps the weight of {@link Estimator#PRIOR_SECONDS} reference seconds against the pace seen. */
	@Test
	void theObservedPaceMovesTheEstimateInProportionToHowMuchHasRun() {
		Probe done = probe("done", 120);
		Estimator.Range r = Estimator.remaining(List.of(took(done, 360, 1)), List.of(probe("left", 100)), 1.0);
		// (1.0 * 120 + 360) / (120 + 120) = 2.0
		assertThat(r.point()).isEqualTo(Duration.ofSeconds(200));
	}

	/** A re-run doubles a probe's time without saying anything about the pace of the probes after it. */
	@Test
	void reRunAttemptsDoNotInflateThePace() {
		Probe done = probe("done", 120);
		Estimator.Range once = Estimator.remaining(List.of(took(done, 120, 1)), List.of(probe("left", 100)), 1.0);
		Estimator.Range twice = Estimator.remaining(List.of(took(done, 240, 2)), List.of(probe("left", 100)), 1.0);
		assertThat(twice.point()).isEqualTo(once.point()).isEqualTo(Duration.ofSeconds(100));
	}

	/** The calibration times a CPU kernel; GPU probes keep it until GPU probes have run. */
	@Test
	void cpuAndGpuProbesArePacedApart() {
		Estimator.Range r = Estimator.remaining(List.of(took(probe("cpu", 120), 360, 1)),
				List.of(gpuProbe("gpu", 100)), 1.0);
		assertThat(r.point()).isEqualTo(Duration.ofSeconds(100));
		assertThat(Estimator.expected(gpuProbe("gpu", 100), List.of(took(probe("cpu", 120), 360, 1)), 1.0))
				.isEqualTo(Duration.ofSeconds(100));
		assertThat(Estimator.expected(probe("cpu2", 100), List.of(took(probe("cpu", 120), 360, 1)), 1.0))
				.isEqualTo(Duration.ofSeconds(200));
	}

	/**
	 * The quick runs of 2026-12-04, replayed probe by probe: after each probe, the time left as estimated stays
	 * within a factor of 1.6 of the time that was really left (while more than two minutes were left). The single
	 * global pace the estimate used before said 3 to 5 minutes left on the MX150 run with 13 left, and jumped from
	 * 16 to 23 minutes to 35 to 50 on the Windows run after one re-run.
	 */
	@Test
	void replayedRealRunsKeepTheirEstimatesNearTheTimeReallyLeft() {
		assertReplay(2.10, new Object[][] { { "env", 1, 1 }, { "cpu.kernel-width", 114, 1 },
				{ "cpu.throughput.tinyllama.128", 101, 1 }, { "cpu.throughput.tinyllama.512", 446, 2 },
				{ "gpu.throughput.tinyllama.512", 25, 1 }, { "gpu.throughput.tinyllama.2048", 60, 1 },
				{ "gpu.packed-kquant.tinyllama.static", 38, 1 }, { "gpu.packed-kquant.tinyllama.continuous", 92, 1 },
				{ "gpu.kernel-timing", 35, 1 }, { "launcher.tinyllama", 16, 1 } });
		assertReplay(0.55, new Object[][] { { "env", 3, 1 }, { "cpu.kernel-width", 231, 2 },
				{ "cpu.live.tinyllama", 187, 1 }, { "cpu.throughput.tinyllama.128", 46, 1 },
				{ "cpu.throughput.tinyllama.512", 96, 1 }, { "consistency.tinyllama", 68, 1 },
				{ "grammar.tinyllama", 79, 1 }, { "long-prompt.tinyllama", 461, 1 },
				{ "cpu.hot-path.tinyllama-1.1b", 78, 1 }, { "quality.tinyllama-1.1b", 299, 1 },
				{ "launcher.tinyllama", 17, 1 } });
		assertReplay(0.56, new Object[][] { { "env", 1, 1 }, { "cpu.kernel-width", 109, 1 },
				{ "cpu.live.tinyllama", 148, 1 }, { "cpu.throughput.tinyllama.128", 31, 1 },
				{ "cpu.throughput.tinyllama.512", 77, 1 }, { "consistency.tinyllama", 48, 1 },
				{ "grammar.tinyllama", 48, 1 }, { "long-prompt.tinyllama", 402, 1 },
				{ "cpu.hot-path.tinyllama-1.1b", 65, 1 }, { "quality.tinyllama-1.1b", 272, 1 },
				{ "launcher.tinyllama", 8, 1 } });
	}

	private static void assertReplay(double scale, Object[][] run) {
		List<Estimator.Finished> finished = new java.util.ArrayList<>();
		for (int k = 0; k < run.length; k++) {
			finished.add(took(ProbeCatalog.byId((String) run[k][0]), (Integer) run[k][1], (Integer) run[k][2]));
			List<Probe> left = new java.util.ArrayList<>();
			long actualLeft = 0;
			for (int j = k + 1; j < run.length; j++) {
				left.add(ProbeCatalog.byId((String) run[j][0]));
				actualLeft += (Integer) run[j][1];
			}
			if (actualLeft < 120)
				continue;
			double ratio = Estimator.remaining(finished, left, scale).point().toSeconds() / (double) actualLeft;
			assertThat(ratio).as("estimate over actual after %s at scale %.2f", run[k][0], scale).isBetween(1 / 1.6,
					1.6);
		}
	}
}
