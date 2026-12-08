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

/** RAM other programs hold: in use from {@code /proc/meminfo} minus each own process's anonymous and shared pages. */
class HostMemoryTest {

	private static final String MEMINFO = """
			MemTotal:       65784192 kB
			MemFree:         1203316 kB
			MemAvailable:   50574732 kB
			Buffers:          402212 kB
			Cached:         47011544 kB
			""";

	@Test
	void inUseIsTotalLessAvailableSoPageCacheIsNotCounted() {
		assertThat(HostMemory.inUseBytes(MEMINFO)).isEqualTo((65784192L - 50574732L) * 1024);
		assertThat(HostMemory.inUseBytes("MemTotal: 100 kB\n")).isEqualTo(-1);
		assertThat(HostMemory.inUseBytes("")).isEqualTo(-1);
	}

	/** A memory-mapped model is file-backed: page cache, available to others, so not the probe's own either. */
	@Test
	void ownIsAnonymousAndSharedMemoryNotFileBackedPages() {
		String status = """
				Name:	java
				VmRSS:	 1900000 kB
				RssAnon:	  700000 kB
				RssFile:	 1150000 kB
				RssShmem:	   50000 kB
				""";
		assertThat(HostMemory.ownBytes(status)).isEqualTo(750000L * 1024);
	}

	@Test
	void aProcessThatExitedOrIsAZombieHasNoReading() {
		assertThat(HostMemory.ownBytes("")).isEqualTo(-1);
		assertThat(HostMemory.ownBytes("Name:	java\nState:	Z (zombie)\n")).isEqualTo(-1);
		assertThat(HostMemory.otherBytes(java.util.List.of(Long.MAX_VALUE))).isEqualTo(-1);
	}
}
