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

import java.util.Set;

import org.junit.jupiter.api.Test;

class GpuLoadTest {

	private static final String APPS = """
			58879, /usr/lib/jvm/java-25-openjdk-amd64/bin/java, 916
			58918, /usr/lib/jvm/java-25-openjdk-amd64/bin/java, 914
			60001, /app/chat/Chat --type=renderer --user-data-dir=/home/someone/.config/chat --lang=uk,en, 141
			""";

	@Test
	void ownProcessesMemoryIsSummedAndOtherComputeProcessesAreOnlyCounted() {
		GpuLoad.Sample s = GpuLoad.computeApps(APPS, Set.of(58879L, 58918L));
		assertThat(s).isEqualTo(new GpuLoad.Sample(1830, 1, true));
		assertThat(s.toString()).doesNotContain("someone").doesNotContain("Chat").doesNotContain("60001");
	}

	@Test
	void noToolOrNoProcessesIsAnEmptySample() {
		assertThat(GpuLoad.computeApps("", Set.of(1L))).isEqualTo(new GpuLoad.Sample(0, 0, true));
		assertThat(GpuLoad.computeApps("No running processes found\n", Set.of(1L)).otherProcesses()).isZero();
	}

	/** Windows reports no per-process memory: the probe's own figure is unknown, and others are not counted. */
	@Test
	void aLineOfTheProbesWithoutAMemoryFigureLeavesItsOwnMemoryUnknown() {
		String windows = "4242, C:\\Program Files\\Java\\bin\\java.exe, [N/A]\n5151, C:\\Chat\\chat.exe, [N/A]\n";
		assertThat(GpuLoad.computeApps(windows, Set.of(4242L))).isEqualTo(new GpuLoad.Sample(0, 0, false));
		assertThat(GpuLoad.computeApps("5151, C:\\Chat\\chat.exe, [N/A]\n", Set.of(4242L)))
				.isEqualTo(new GpuLoad.Sample(0, 0, true));
	}

	@Test
	void deviceMemoryIsSummedOverDevicesAndUtilizationIsTheBusiest() {
		assertThat(GpuLoad.device("616, 4\n")).isEqualTo(new GpuLoad.Device(616, 4));
		assertThat(GpuLoad.device("1000, 3\n2000, 47\n")).isEqualTo(new GpuLoad.Device(3000, 47));
		assertThat(GpuLoad.device("[N/A], 5\n")).isEqualTo(new GpuLoad.Device(-1, 5));
		assertThat(GpuLoad.device("")).isEqualTo(new GpuLoad.Device(-1, -1));
	}

	@Test
	void utilizationIsTheBusiestDeviceAndMinusOneWithoutAReading() {
		assertThat(GpuLoad.utilizationPercent("10\n")).isEqualTo(10);
		assertThat(GpuLoad.utilizationPercent("3\n47\n")).isEqualTo(47);
		assertThat(GpuLoad.utilizationPercent("")).isEqualTo(-1);
		assertThat(GpuLoad.busy(java.util.List.of(35, 12, 40))).isFalse(); // the quietest sample decides
		assertThat(GpuLoad.busy(java.util.List.of(35, 25, 40))).isTrue();
	}
}
