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


import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * How much of the GPU and of memory other programs used while a probe ran, beside
 * {@link ProbeOutcome#otherCpuShare()}. Only amounts are kept, never which programs they were.
 *
 * @param gpuPercent the GPU's mean utilization over the samples taken while none of the probe's processes held
 *                   device memory (before a GPU probe starts, and throughout a probe that stays off the GPU)
 * @param gpuMiB     the median, over the samples, of the device memory in use that the probe's processes did not
 *                   hold (the desktop's included)
 * @param ramMiB     the median, over the samples, of the RAM in use that neither the probe's processes nor the kit
 *                   held (the operating system's included)
 *                   <p>
 *                   Each is -1 without a reading: no {@code nvidia-smi}, no per-process device memory (Windows), RAM
 *                   outside Linux, a probe too short to sample, or a checkpoint written before these were kept.
 */
record OtherLoad(int gpuPercent, long gpuMiB, long ramMiB) {

	/** No reading of any kind. */
	static final OtherLoad NONE = new OtherLoad(-1, -1, -1);

	/**
	 * The amounts with a reading, e.g. {@code used 12.3% of the CPU and 4% of the GPU, and held 616 MiB of GPU memory
	 * and 14.5 GiB of RAM}; {@code upTo} puts "up to" before the memory, for the largest over several probes.
	 */
	static String amounts(double cpuShare, OtherLoad l, boolean upTo) {
		List<String> used = new ArrayList<>();
		used.add(String.format(Locale.ROOT, "%.1f%% of the CPU", cpuShare * 100));
		if (l.gpuPercent() >= 0)
			used.add(l.gpuPercent() + "% of the GPU");
		List<String> held = new ArrayList<>();
		if (l.gpuMiB() >= 0)
			held.add(size(l.gpuMiB()) + " of GPU memory");
		if (l.ramMiB() >= 0)
			held.add(size(l.ramMiB()) + " of RAM");
		return "used " + and(used) + (held.isEmpty() ? "" : ", and held " + (upTo ? "up to " : "") + and(held));
	}

	/** The GPU amounts with a reading, e.g. {@code 4% of the GPU, 616 MiB of GPU memory}; empty without one. */
	static String gpuAmounts(OtherLoad l) {
		List<String> parts = new ArrayList<>();
		if (l.gpuPercent() >= 0)
			parts.add(l.gpuPercent() + "% of the GPU");
		if (l.gpuMiB() >= 0)
			parts.add(size(l.gpuMiB()) + " of GPU memory");
		return String.join(", ", parts);
	}

	/** {@code 616 MiB} below a GiB, {@code 14.5 GiB} from one up. */
	static String size(long mib) {
		return mib < 1024 ? mib + " MiB" : String.format(Locale.ROOT, "%.1f GiB", mib / 1024.0);
	}

	private static String and(List<String> parts) {
		return parts.size() == 1 ? parts.get(0) : parts.get(0) + " and " + parts.get(1);
	}
}
