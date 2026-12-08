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


import java.util.regex.Pattern;

/**
 * The runner's record of one probe: its status, how long it took, how many attempts the noise rule asked
 * for, the share of CPU other processes used while it ran, the most device memory its own processes held,
 * whether another program used the GPU during or just before it, and how much of the GPU and of memory other
 * programs used. It says how much other programs used, never which programs they were.
 */
record ProbeOutcome(String id, String status, long wallMillis, int attempts, String note, double otherCpuShare,
		long ownGpuPeakMiB, boolean gpuBusy, OtherLoad otherLoad) {

	/**
	 * The list of other GPU processes, with their process IDs and command lines, that kit 0.1.2 and earlier put in
	 * the note: {@code other GPU processes: <pid> <command line>, ... .}, before {@code still: }, {@code failed: },
	 * {@code no checks ran} or the end.
	 */
	private static final Pattern OLD_GPU_PROCESS_LIST = Pattern
			.compile("(?s)other GPU processes: .*?\\.(?:\\s+(?=still: |failed: |no checks ran)|\\s*$)");

	/** An older checkpoint's note loses its list of other GPU processes; a missing load reads as no reading. */
	ProbeOutcome {
		note = note == null ? "" : OLD_GPU_PROCESS_LIST.matcher(note).replaceAll("").trim();
		otherLoad = otherLoad == null ? OtherLoad.NONE : otherLoad;
	}

	/** An outcome without load samples: the probe never started, or the runner failed around it. */
	ProbeOutcome(String id, String status, long wallMillis, int attempts, String note, double otherCpuShare,
			long ownGpuPeakMiB, boolean gpuBusy) {
		this(id, status, wallMillis, attempts, note, otherCpuShare, ownGpuPeakMiB, gpuBusy, OtherLoad.NONE);
	}

	/** A check probe whose checks all passed. */
	static final String PASS = "PASS";
	/** A check probe with at least one failed check. */
	static final String FAIL = "FAIL";
	/** A reading probe whose readings are within the noise rule. */
	static final String DONE = "DONE";
	/** A reading probe still noisy, still under load, or still without a valid repetition, after its re-runs. */
	static final String NOISY = "NOISY";
	/** The child JVM crashed, exited non-zero or wrote no report. */
	static final String ERROR = "ERROR";
	static final String TIMEOUT = "TIMEOUT";
}
