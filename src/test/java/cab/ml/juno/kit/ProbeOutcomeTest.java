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

import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A probe's outcome keeps how much other programs used, never which programs: a note written by kit 0.1.2 loses its
 * list of other GPU processes (process IDs and full command lines) when it is read, so re-rendering or ingesting an
 * older run does not carry it on.
 */
class ProbeOutcomeTest {

	private static final String CMDLINE = "4321 /app/chat/Chat --type=renderer --crash-reporter=0f1e2d3c?no_channel"
			+ " --user-data-dir=/home/someone/.var/app/chat/config --codec-path=/home/someone/lib/codec-2.7.0-linux64.8.so"
			+ " --lang=uk --enable-features=A?B";

	@Test
	void anOldPassingNoteThatWasOnlyTheProcessListBecomesEmpty() {
		assertThat(outcome("other GPU processes: " + CMDLINE + ".").note()).isEmpty();
		assertThat(outcome("other GPU processes: " + CMDLINE + ", 99 /usr/bin/other.").note()).isEmpty();
	}

	@Test
	void anOldNoteKeepsItsReRunsFailuresAndStillReasons() {
		assertThat(outcome("other GPU processes: " + CMDLINE + ". failed: prefill matches; decode matches").note())
				.isEqualTo("failed: prefill matches; decode matches");
		assertThat(outcome("attempt 1 re-run: other processes used 10.2% of the CPU; another program used the GPU."
				+ " attempt 2 re-run: other processes used 11.5% of the CPU; another program used the GPU."
				+ " other GPU processes: " + CMDLINE + ". still: other processes used 12.9% of the CPU;"
				+ " another program used the GPU").note())
				.isEqualTo("attempt 1 re-run: other processes used 10.2% of the CPU; another program used the GPU."
						+ " attempt 2 re-run: other processes used 11.5% of the CPU; another program used the GPU."
						+ " still: other processes used 12.9% of the CPU; another program used the GPU");
		assertThat(outcome("attempt 1 re-run: generation t/s spread 18% > 15%.").note())
				.isEqualTo("attempt 1 re-run: generation t/s spread 18% > 15%.");
	}

	@Test
	void anOldCheckpointWithoutOtherLoadReadsAsNoReadingAndANewOneRoundTrips(@TempDir Path dir) throws Exception {
		Path old = dir.resolve("old.json");
		Files.writeString(old, """
				{"id":"gpu.live.tinyllama","status":"PASS","wallMillis":96000,"attempts":1,
				 "note":"other GPU processes: %s.","otherCpuShare":0.198,"ownGpuPeakMiB":2748,"gpuBusy":true}
				""".formatted(CMDLINE));
		ProbeOutcome read = Json.read(old, ProbeOutcome.class);
		assertThat(read.otherLoad()).isEqualTo(OtherLoad.NONE);
		assertThat(read.note()).isEmpty();
		assertThat(read.ownGpuPeakMiB()).isEqualTo(2748);

		ProbeOutcome now = new ProbeOutcome("gpu.live.tinyllama", ProbeOutcome.PASS, 96_000, 1, "", 0.198, 2748, true,
				new OtherLoad(4, 616, 14848));
		Path fresh = dir.resolve("new.json");
		Json.write(fresh, now);
		assertThat(Json.read(fresh, ProbeOutcome.class)).isEqualTo(now);
		assertThat(Files.readString(fresh)).doesNotContain("other GPU processes");
	}

	private static ProbeOutcome outcome(String note) {
		return new ProbeOutcome("p", ProbeOutcome.PASS, 1, 1, note, 0.1, 0, true);
	}
}
