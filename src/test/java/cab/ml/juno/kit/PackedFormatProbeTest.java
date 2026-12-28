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
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.MmqOptions;

/** The packed-format probe on the synthetic model without a GPU, and the packed verdict on canned engine logs. */
class PackedFormatProbeTest {

	private static final String KERNEL = PackedKquantProbe.KERNEL_LOADED + " (4 formats)";
	private static final String ENABLED = MmqOptions.ENABLED_NOTICE + " (mmq=auto)";
	private static final String EXPANDED = "Llama: weights expanded to FP16 on the CUDA device, 2.0 bytes per weight: Q4_1";

	private static ProbeReport run(Path model, String type) throws Exception {
		return new PackedFormatProbe().run("gpu.packed-kquant.synthetic", Map.of("model", model.toString(), "type", type,
				"childHeap", "1g", "nPrompt", "32", "nGen", "8", "gpu", "false", "schedule", "static"));
	}

private static List<Path> copies() throws Exception {
	try (Stream<Path> files = Files.list(Path.of(System.getProperty("java.io.tmpdir")))) {
		return files.filter(p -> p.getFileName().toString().startsWith("juno-kit-packed")).sorted().toList();
	}
}

/** Off the GPU everything holds but the packed path itself, on a copy that is in the format and gone afterwards. */
	@Test
	void theCopyIsInTheFormatAnswersAndIsDeleted(@TempDir Path dir) throws Exception {
		Path model = SyntheticGguf.writeF16(dir);
		List<Path> before = copies();
		ProbeReport r = run(model, "Q8_0");
		assertThat(r.checks()).hasSize(6);
		assertThat(r.checks().get(0).name()).isEqualTo("a copy of the model is quantized to Q8_0");
		assertThat(r.checks().subList(0, 5)).allSatisfy(c -> assertThat(c.passed()).as(c.name() + ": " + c.detail())
				.isTrue());
		assertThat(r.checks().get(5).passed()).isFalse();
		assertThat(r.passed()).isFalse();
		assertThat(r.facts()).containsEntry("format", "Q8_0").containsKeys("copyBytes", "ttftMs", "peakDeviceMiB");
		assertThat(copies()).isEqualTo(before);
	}

	@Test
	void aFormatTheCommandRefusesFailsWithItsMessageAndRunsNothing(@TempDir Path dir) throws Exception {
		ProbeReport r = run(SyntheticGguf.writeF16(dir), "IQ4_NL");
		assertThat(r.passed()).isFalse();
		assertThat(r.checks()).hasSize(1);
		assertThat(r.checks().get(0).detail()).contains("quantize exited 1").contains("IQ4_NL");
	}

	/** The engine says packed weights are enabled once per model, whatever its formats: an expanded one must fail. */
	@Test
	void aModelWithAnExpandedFormatIsNotPacked() {
		assertThat(PackedKquantProbe.notPacked(List.of(ENABLED, KERNEL))).isNull();
		assertThat(PackedKquantProbe.notPacked(List.of(ENABLED, EXPANDED, KERNEL))).contains("Q4_1");
		assertThat(PackedKquantProbe.notPacked(List.of(ENABLED, KERNEL, PackedKquantProbe.FALLBACK)))
				.contains(PackedKquantProbe.FALLBACK);
		assertThat(PackedKquantProbe.notPacked(List.of(KERNEL))).contains("does not show the packed path active");
		assertThat(PackedKquantProbe.notPacked(List.of(ENABLED))).contains("does not show the packed path active");
	}

	/** Every format with a packed kernel has an entry; Q4_K and Q6_K are in the Q4_K_M file. */
	@Test
	void theCatalogHasAnEntryForEveryPackedFormat() {
		assertThat(Stream.of("tinyllama.static", "tinyllama-1.1b-q2_k", "tinyllama-1.1b-q3_k", "tinyllama-1.1b-q5_k",
				"tinyllama-1.1b-q8_0", "llama-3.2-1b-q4_0", "llama-3.2-1b-iq4_nl"))
				.allSatisfy(m -> assertThat(ProbeCatalog.byId("gpu.packed-kquant." + m)).isNotNull());
	}
}
