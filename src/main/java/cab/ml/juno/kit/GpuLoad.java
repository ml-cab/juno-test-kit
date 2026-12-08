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


import java.nio.file.Path;
import java.util.List;
import java.util.Set;

/**
 * What {@code nvidia-smi} says about GPU use: the device memory held by the probe's own processes, how many other
 * compute processes are on the device, and the device's memory in use and utilization. Graphics programs do not
 * appear as compute processes, so utilization sampled before a GPU probe starts stands in for them. Which programs
 * the other processes are is never kept: their command lines carry user names, paths and session tokens.
 */
final class GpuLoad {

	/** Utilization above this, on the quietest of the samples taken before a GPU probe, means another program. */
	static final int BUSY_UTILIZATION = 20;
	static final List<String> COMPUTE_APPS = List.of("nvidia-smi",
			"--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits");
	static final List<String> UTILIZATION = List.of("nvidia-smi", "--query-gpu=utilization.gpu",
			"--format=csv,noheader,nounits");
	static final List<String> DEVICE = List.of("nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
			"--format=csv,noheader,nounits");

	/**
	 * {@code ownMiB} summed over the probe's processes; {@code otherProcesses} counts the other compute processes
	 * with a memory figure; {@code ownKnown} is false when a line that may be the probe's gave no memory figure
	 * (Windows reports none), so {@code ownMiB} may be short.
	 */
	record Sample(long ownMiB, int otherProcesses, boolean ownKnown) {
	}

	/** Memory in use summed over the devices and the busiest device's utilization; -1 for no reading. */
	record Device(long usedMiB, int utilizationPercent) {
	}

	private GpuLoad() {
	}

	/**
	 * {@code nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits}. The
	 * process name, which may hold commas, is not read.
	 */
	static Sample computeApps(String csv, Set<Long> ownPids) {
		long own = 0;
		int others = 0;
		boolean ownKnown = true;
		for (String line : csv.split("\n")) {
			String[] f = line.split(",");
			if (f.length < 3)
				continue;
			long pid = parse(f[0]);
			long mib = parse(f[f.length - 1]);
			boolean mine = pid < 0 || ownPids.contains(pid);
			if (mib < 0)
				ownKnown &= !mine;
			else if (mine)
				own += mib;
			else
				others++;
		}
		return new Sample(own, others, ownKnown);
	}

	/** {@code nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits}. */
	static Device device(String csv) {
		long used = -1;
		int busiest = -1;
		for (String line : csv.split("\n")) {
			String[] f = line.split(",");
			if (f.length != 2)
				continue;
			long mib = parse(f[0]);
			long percent = parse(f[1]);
			if (mib >= 0)
				used = Math.max(used, 0) + mib;
			if (percent >= 0)
				busiest = (int) Math.max(busiest, percent);
		}
		return new Device(used, busiest);
	}

	/** The busiest device's utilization in percent, or -1 without a reading. */
	static int utilizationPercent(String csv) {
		int max = -1;
		for (String line : csv.split("\n")) {
			try {
				max = Math.max(max, Integer.parseInt(line.trim()));
			} catch (NumberFormatException ignored) {
			}
		}
		return max;
	}

	/** Busy when even the quietest sample is above {@link #BUSY_UTILIZATION}. */
	static boolean busy(List<Integer> samples) {
		int min = Integer.MAX_VALUE;
		for (int s : samples)
			if (s >= 0)
				min = Math.min(min, s);
		return min != Integer.MAX_VALUE && min > BUSY_UTILIZATION;
	}

	private static long parse(String field) {
		try {
			return Long.parseLong(field.trim());
		} catch (NumberFormatException e) {
			return -1;
		}
	}

	/** One {@code nvidia-smi} call, or an empty string where the tool is absent or fails. */
	static String query(List<String> cmd) {
		String out = KitBootstrap.runQuietly(Path.of(".").toAbsolutePath(), cmd);
		return out == null ? "" : out;
	}
}
