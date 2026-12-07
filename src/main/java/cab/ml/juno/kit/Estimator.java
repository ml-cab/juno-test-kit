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


import java.time.Duration;
import java.util.List;

/**
 * Run-time estimates: each probe's reference cost, scaled by the calibration probe's reading against the
 * reference host's, plus download time at the measured rate, shown as a range.
 */
final class Estimator {

	/** The range shown around the point estimate. */
	static final double LOW = 0.85;
	static final double HIGH = 1.20;
	/** A calibration reading outside these multiples of the reference host's is clamped. */
	static final double MIN_SCALE = 0.25;
	static final double MAX_SCALE = 8.0;
	/** The weight of the calibrated scale against the observed pace, in reference seconds of finished probes. */
	static final double PRIOR_SECONDS = 120;

	record Range(Duration low, Duration point, Duration high) {

		static Range of(double seconds) {
			return new Range(Duration.ofSeconds(Math.round(seconds * LOW)), Duration.ofSeconds(Math.round(seconds)),
					Duration.ofSeconds(Math.round(seconds * HIGH)));
		}
	}

	private Estimator() {
	}

	/** This host's calibration time over the reference host's; 1.0 when either is missing. */
	static double scale(double calibrationMs, double referenceCalibrationMs) {
		if (!(calibrationMs > 0) || !(referenceCalibrationMs > 0))
			return 1.0;
		return Math.max(MIN_SCALE, Math.min(MAX_SCALE, calibrationMs / referenceCalibrationMs));
	}

	static Range estimate(List<Probe> probes, double scale, long downloadBytes, double bytesPerSecond) {
		double seconds = referenceSeconds(probes) * scale;
		if (downloadBytes > 0 && bytesPerSecond > 0)
			seconds += downloadBytes / bytesPerSecond;
		return Range.of(seconds);
	}

	/** A finished probe: how long it took over all its attempts. */
	record Finished(Probe probe, Duration took, int attempts) {
	}

	/**
	 * Time left for {@code left}: each probe's reference cost at the pace of its own class, CPU or GPU. A class's
	 * pace starts at the calibrated scale and moves toward the pace its finished probes showed, in proportion to how
	 * many reference seconds of them have run against the calibration's weight of {@link #PRIOR_SECONDS}. A
	 * probe's time per attempt counts: a noise re-run says nothing about the probes after it.
	 */
	static Range remaining(List<Finished> finished, List<Probe> left, double calibratedScale) {
		double seconds = 0;
		for (Probe p : left)
			seconds += p.refCostSeconds() * pace(p, finished, calibratedScale);
		return Range.of(seconds);
	}

	/** How long {@code probe} should take, at the pace of its class so far. */
	static Duration expected(Probe probe, List<Finished> finished, double calibratedScale) {
		return Duration.ofSeconds(Math.round(probe.refCostSeconds() * pace(probe, finished, calibratedScale)));
	}

	private static double pace(Probe probe, List<Finished> finished, double calibratedScale) {
		boolean gpu = probe.requirements().needsGpu();
		double ref = 0;
		double took = 0;
		for (Finished f : finished)
			if (f.probe().requirements().needsGpu() == gpu) {
				ref += f.probe().refCostSeconds();
				took += f.took().toMillis() / 1000.0 / Math.max(1, f.attempts());
			}
		double pace = (calibratedScale * PRIOR_SECONDS + took) / (PRIOR_SECONDS + ref);
		return Math.max(MIN_SCALE, Math.min(MAX_SCALE, pace));
	}

	private static double referenceSeconds(List<Probe> probes) {
		double s = 0;
		for (Probe p : probes)
			s += p.refCostSeconds();
		return s;
	}
}
