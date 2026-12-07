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

/** How the kit names a host in file and folder names and in its reports. */
class HostNamingTest {

	/** The JVM reports {@code amd64} for every 64-bit x86 CPU, Intel included; testers read it as the vendor. */
	@Test
	void theArchitectureIsTheInstructionSetUnderTheNameTestersKnow() {
		assertThat(KitBootstrap.archName("amd64")).isEqualTo("x86_64");
		assertThat(KitBootstrap.archName("x86_64")).isEqualTo("x86_64");
		assertThat(KitBootstrap.archName("aarch64")).isEqualTo("arm64");
		assertThat(KitBootstrap.archName("i686")).isEqualTo("x86");
		assertThat(KitBootstrap.archName("riscv64")).isEqualTo("riscv64");
		assertThat(KitBootstrap.archName(null)).isEqualTo("unknown");
	}

	@Test
	void theCpuKeepsItsVendorAndModelAndLosesMarketingNoise() {
		assertThat(KitBootstrap.cpuWords("Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz")).isEqualTo("intel-core-i7-8550u");
		assertThat(KitBootstrap.cpuWords("12th Gen Intel(R) Core(TM) i5-1240P")).isEqualTo("intel-core-i5-1240p");
		assertThat(KitBootstrap.cpuWords("Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz")).isEqualTo("intel-xeon-e5-1650-v2");
		assertThat(KitBootstrap.cpuWords("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics")).isEqualTo("amd-ryzen-7-7840hs");
		assertThat(KitBootstrap.cpuWords("AMD Ryzen 9 5950X 16-Core Processor")).isEqualTo("amd-ryzen-9-5950x");
		assertThat(KitBootstrap.cpuWords("Apple M2")).isEqualTo("apple-m2");
		assertThat(KitBootstrap.cpuWords(null)).isEmpty();
	}

	@Test
	void theGpuDropsItsVendorWhichItsProductLineAlreadyNames() {
		assertThat(KitBootstrap.gpuWords("NVIDIA GeForce MX150")).isEqualTo("geforce-mx150");
		assertThat(KitBootstrap.gpuWords("AMD Radeon RX 7900 XTX")).isEqualTo("radeon-rx-7900-xtx");
	}

	@Test
	void theHostLabelIsOsArchitectureCpuAndFirstGpu() {
		assertThat(KitBootstrap.hostLabel("Linux", "amd64", "Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz",
				"NVIDIA GeForce MX150")).isEqualTo("linux-x86_64-intel-core-i7-8550u-geforce-mx150");
		assertThat(KitBootstrap.hostLabel("Windows 11", "amd64", "12th Gen Intel(R) Core(TM) i5-1240P", null))
				.isEqualTo("windows-x86_64-intel-core-i5-1240p");
		assertThat(KitBootstrap.hostLabel("Mac OS X", "aarch64", "Apple M2", null)).isEqualTo("macos-arm64-apple-m2");
		assertThat(KitBootstrap.hostLabel("Windows", "amd64", null, null)).isEqualTo("windows-x86_64");
	}

	@Test
	void theResultsZipIsNamedByTheHostLabelAndTheStartTime() {
		assertThat(KitBootstrap.zipName("20261204T213228Z", "linux-x86_64-intel-core-i7-8550u-geforce-mx150"))
				.isEqualTo("juno-kit-results-linux-x86_64-intel-core-i7-8550u-geforce-mx150-20261204T213228Z.zip");
	}

	@Test
	void aMavenModuleLineBecomesTheBuildsProgressLine() {
		assertThat(KitBootstrap.moduleLine("[INFO] Building api 0.1.2                                     [3/16]"))
				.isEqualTo("  module 3 of 16: api");
		assertThat(KitBootstrap.moduleLine(
				"[INFO] Building Java Unified Neural Orchestration 0.1.2                  [1/16]"))
				.isEqualTo("  module 1 of 16: Java Unified Neural Orchestration");
		assertThat(KitBootstrap.moduleLine("[INFO] BUILD SUCCESS")).isNull();
	}

	/** The summary prints the GPU name alone when the vendor tool already starts it with the vendor. */
	@Test
	void aGpuNameIsNotPrefixedTwiceWithItsVendor() {
		assertThat(new HostInfo.Gpu("NVIDIA", "NVIDIA GeForce MX150", 2L << 30, "535").displayName())
				.isEqualTo("NVIDIA GeForce MX150");
		assertThat(new HostInfo.Gpu("AMD", "Radeon RX 7900 XTX", 24L << 30, "6.2").displayName())
				.isEqualTo("AMD Radeon RX 7900 XTX");
	}
}
