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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class CompleteModelsTest {

	private static final String COMMIT = "06d6d22d01f195882b72a67bb22acf55605ff1bd";

	/** The first catalog probe on {@code model} whose backend is the GPU or not. */
	private static Probe probe(String model, boolean gpu) {
		return ProbeCatalog.all().stream().filter(p -> p.models().equals(List.of(model)))
				.filter(p -> (p.requirements().anyGpu() || p.requirements().cuda() || p.requirements().rocm()) == gpu)
				.findFirst().orElseThrow();
	}

	private static ProbeOutcome outcome(Probe p, String status) {
		return new ProbeOutcome(p.id(), status, 1000, 1, "", 0.01, 0, false);
	}

	@Test
	void aModelPassesOnABackendOnlyWhenEveryProbeOfItThatRanPassed() {
		Probe cpu = probe("tinyllama-1.1b", false);
		Probe gpu = probe("tinyllama-1.1b", true);
		Probe vision = probe("moondream2", false);

		List<CompleteModels.Pass> passes = CompleteModels.passes(ProbeCatalog.all(),
				List.of(outcome(cpu, ProbeOutcome.DONE), outcome(gpu, ProbeOutcome.FAIL),
						outcome(vision, ProbeOutcome.PASS), new ProbeOutcome("no.such.probe", "PASS", 1, 1, "", 0, 0, false)));

		assertThat(passes).containsExactly(new CompleteModels.Pass("tinyllama-1.1b", "cpu"),
				new CompleteModels.Pass("moondream2", "cpu"));
		assertThat(CompleteModels.passes(ProbeCatalog.all(), List.of(outcome(cpu, ProbeOutcome.NOISY)))).isEmpty();
	}

	@Test
	void hostsAreAddedAndRefreshedNeverDropped() {
		CompleteModels.Pass tinyCpu = new CompleteModels.Pass("tinyllama-1.1b", "cpu");
		CompleteModels c = new CompleteModels(List.of())
				.with(List.of(tinyCpu), KitModels.all(), "linux-amd64-a", "c1", "20261201T000000Z")
				.with(List.of(tinyCpu), KitModels.all(), "windows-amd64-b", "c1", "20261202T000000Z")
				.with(List.of(tinyCpu), KitModels.all(), "linux-amd64-a", "c2", "20261203T000000Z")
				.with(List.of(new CompleteModels.Pass("not-in-the-list", "gpu")), KitModels.all(), "h", "c", "r");

		assertThat(c.models()).hasSize(1);
		CompleteModels.Model m = c.models().get(0);
		assertThat(m.sha256()).isEqualTo(KitModels.byId("tinyllama-1.1b").sha256());
		assertThat(m.tested()).containsExactly(
				new CompleteModels.Tested("linux-amd64-a", "cpu", "c2", "20261203T000000Z"),
				new CompleteModels.Tested("windows-amd64-b", "cpu", "c1", "20261202T000000Z"));
	}

	@Test
	void aFinishedRunFolderIsRecordedByItsManifestAndCheckpoint(@TempDir Path tmp) throws Exception {
		Probe cpu = probe("tinyllama-1.1b", false);
		Path run = Files.createDirectories(tmp.resolve("run"));
		Map<String, Object> host = Map.of("os", "Linux", "arch", "amd64", "cpuModel",
				"Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz");
		new Manifest(Manifest.SCHEMA_VERSION, "run", "0.1.2", COMMIT, false, "ab12", "quick", List.of(cpu.id()),
				"20261207T100000Z", "20261207T110000Z", host).write(run.resolve(Manifest.FILE));
		Checkpoint.start("quick", List.of(cpu.id()), List.of("--suite", "quick"), "20261207T100000Z")
				.with(outcome(cpu, ProbeOutcome.DONE)).save(run);
		Path file = CompleteModels.file(tmp.resolve("kit"));

		assertThat(CompleteModels.record(run, file)).containsExactly("tinyllama-1.1b (cpu)");

		CompleteModels.Tested t = CompleteModels.read(file).models().get(0).tested().get(0);
		assertThat(t).isEqualTo(new CompleteModels.Tested(Ingest.hostLabel(host), "cpu", COMMIT, "20261207T100000Z"));
		assertThat(t.host()).contains("xeon-e5-1650-v2");
		assertThat(CompleteModels.record(tmp.resolve("not-a-run"), file)).isEmpty();
	}
}
