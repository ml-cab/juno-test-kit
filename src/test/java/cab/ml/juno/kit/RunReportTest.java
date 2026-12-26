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
import java.util.Set;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The run summary and its two renderings, {@code SUMMARY.txt} and {@code report.html}, over a run with a passing and
 * a failing check probe, a re-run throughput reading, a kernel-width reading and probes skipped for memory.
 */
class RunReportTest {

	private static final String COMMIT = "a29189bcfbd9c20b45df952d2bf47f24c606a12f";

	@TempDir
	Path run;

	private RunSummary summary;

	@BeforeEach
	void writeRun() throws Exception {
		Path probes = Files.createDirectories(run.resolve(RunSession.PROBES_DIR));
		Json.write(probes.resolve("launcher.tinyllama.json"), new ProbeReport("launcher.tinyllama", ProbeKind.CHECK, true,
				List.of(new ProbeReport.Check("local mode answers", true, "HTTP 200: 1. Red\n2. Blue\n"),
						new ProbeReport.Check("exits cleanly", true, "exit code 0")),
				List.of(), Map.of()));
		Json.write(probes.resolve("grammar.tinyllama.json"), new ProbeReport("grammar.tinyllama", ProbeKind.CHECK, false,
				List.of(new ProbeReport.Check("json_schema answer parses", true, "{\"ok\": true}"),
						new ProbeReport.Check("unsupported keyword is HTTP 400", false, "HTTP 200: <script>x</script>")),
				List.of(), Map.of()));
		Json.write(probes.resolve("cpu.throughput.tinyllama.128.json"), new ProbeReport("cpu.throughput.tinyllama.128",
				ProbeKind.READING, null, List.of(),
				List.of(reading("prefill t/s", "t/s", 70.23, 69.21, 70.38, true),
						reading("generation t/s", "t/s", 23.13, 22.84, 23.26, true),
						reading("generation allocation per token in recording", "B/token", 416887, 409853, 460642, false),
						reading("prefill GC pause in token span", "ms", 0, 0, 0, false),
						reading("generation GC pause in token span", "ms", 0, 0, 9.155, false)),
				Map.of()));
		Json.write(probes.resolve("cpu.kernel-width.json"), new ProbeReport("cpu.kernel-width", ProbeKind.READING, null,
				List.of(), List.of(reading("Q4_K 14336x4096 threads 1 128-bit", "ms/call", 15.28, 14.74, 15.38, true),
						reading("Q4_K 14336x4096 threads 1 256-bit", "ms/call", 11.00, 10.54, 11.18, true),
						reading("prefill attention, mistral-7b 32/8/128 heads, 32768 rows over up to 32768 keys, slowest of"
								+ " 212 launches (rows 5856 to 6336)", "ms", 370.63, 367.78, 374.08, false)),
				Map.of()));

		Checkpoint cp = Checkpoint.start("quick",
				List.of("env", "cpu.kernel-width", "cpu.throughput.tinyllama.128", "grammar.tinyllama",
						"launcher.tinyllama", "quality.tinyllama-1.1b"),
				List.of(), "20261204T213228Z")
				.with(new ProbeOutcome("env", ProbeOutcome.DONE, 1_368, 1, "", 0, 0, false))
				.with(new ProbeOutcome("cpu.kernel-width", ProbeOutcome.DONE, 114_000, 1, "", 0, 0, false))
				.with(new ProbeOutcome("cpu.throughput.tinyllama.128", ProbeOutcome.DONE, 446_000, 2,
						"attempt 1 re-run: generation t/s spread 18% > 15%.", 0, 0, false))
				.with(new ProbeOutcome("grammar.tinyllama", ProbeOutcome.FAIL, 48_000, 1,
						"failed: unsupported keyword is HTTP 400", 0, 0, false))
				.with(new ProbeOutcome("launcher.tinyllama", ProbeOutcome.PASS, 16_000, 1, "", 0.123, 0, true,
						new OtherLoad(4, 616, 14848)));
		HostInfo h = HostFixtures.cuda256();
		HostInfo onBattery = new HostInfo(h.os(), h.osVersion(), h.arch(), "Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz",
				4, 8, 8_229_421_056L, h.freeDiskBytes(), h.cpuFlags(), 256, 256, "2", true, false,
				List.of(new HostInfo.Gpu("NVIDIA", "NVIDIA GeForce MX150", 2L << 30, "535.288.01")),
				new HostInfo.Power(true, true, 82), "no", "tsc",
				Map.of("java.version", "25.0.5.1", "mmq", "off", "mmqEffective", "FP16: --mmq off"));
		Manifest m = new Manifest(1, "run", "0.1.2", COMMIT, false, "sha", "quick", cp.selected(), "20261204T213228Z",
				"20261204T214818Z", Map.of());
		Probe skipped = new Probe("cpu.live.tinyllama", "Live checks on TinyLlama", ProbeKind.CHECK, Set.of("quick"),
				Requirements.cpu(10L << 30), List.of(), 1, 1, "LiveChecksProbe", Map.of(), 60, "1g");
		summary = RunSummary.of(m, onBattery, cp, List.of(new Selection.Skip(skipped,
				"memory: needs 10 GiB, the machine reports 7.7 GiB")), probes);
	}

	private static ProbeReport.Reading reading(String name, String unit, double median, double min, double max,
			boolean scored) {
		return new ProbeReport.Reading(name, unit, List.of(min, median, max), false, scored);
	}

	@Test
	void theVerdictCountsProbesByHowTheyEnded() {
		assertThat(summary.verdict()).isEqualTo("1 check passed, 1 failed; 3 measurements, all stable;"
				+ " 1 selected probe did not run; 1 probe not run on this machine");
		assertThat(summary.when()).isEqualTo("2026-12-04 21:32 to 21:48 UTC (15:50)");
		assertThat(summary.hostTitle()).isEqualTo("Intel Core i7-8550U, NVIDIA GeForce MX150");
	}

	@Test
	void attentionNamesTheFailingCheckTheReRunReasonTheBatteryAndTheSkips() {
		assertThat(summary.attention()).anySatisfy(a -> assertThat(a).contains("failed: unsupported keyword is HTTP 400"))
				.anySatisfy(a -> assertThat(a).endsWith("re-run once: generation t/s spread 18% > 15%"))
				.anySatisfy(a -> assertThat(a).contains("on battery power (82%)"))
				.anySatisfy(a -> assertThat(a).contains("did not run: the run stopped before them"))
				.anySatisfy(a -> assertThat(a).isEqualTo(
						"1 probe not run on this machine: memory: needs 10 GiB, the machine reports 7.7 GiB."));
	}

	@Test
	void throughputIsOneTableRowPerPromptWithDerivedColumns() {
		RunSummary.Table t = summary.tables().get(0);
		assertThat(t.title()).isEqualTo("Throughput, TinyLlama 1.1B Chat Q4_K_M");
		assertThat(t.columns()).containsExactly("Backend, prompt", "Prefill t/s", "Generation t/s", "Alloc/token",
				"GC pause", "Spread");
		assertThat(t.rows()).containsExactly(
				List.of("CPU, 128 tokens *", "70.2", "23.1", "407 KiB", "max 9.16 ms", "1.7% / 1.8%"));
		assertThat(t.note()).contains("* re-run for noise");
	}

	@Test
	void kernelWidthReadingsPivotIntoOneRowPerMatrixWithTheWiderVectorsGain() {
		RunSummary.Table t = summary.tables().stream().filter(x -> x.columns().contains("Threads")).findFirst()
				.orElseThrow();
		assertThat(t.columns()).containsExactly("Matrix", "Threads", "128-bit", "256-bit", "256-bit gain");
		assertThat(t.rows()).containsExactly(List.of("Q4_K 14336x4096", "1", "15.3", "11.0", "1.39x"));
	}

	@Test
	void numbersKeepThreeSignificantDigits() {
		assertThat(RunSummary.num(0.5051)).isEqualTo("0.505");
		assertThat(RunSummary.num(6.5925)).isEqualTo("6.59");
		assertThat(RunSummary.num(11.0)).isEqualTo("11.0");
		assertThat(RunSummary.num(410.19)).isEqualTo("410");
		assertThat(RunSummary.num(151936)).isEqualTo("151936");
		assertThat(RunSummary.num(0)).isEqualTo("0");
		assertThat(RunSummary.bytes(416887)).isEqualTo("407 KiB");
	}

	@Test
	void theTextSummaryLeadsWithTheVerdictSpellsOutFailuresAndStaysWithinItsWidth() {
		String text = SummaryText.render(summary);
		assertThat(text.lines().toList().subList(0, 6)).anySatisfy(l -> assertThat(l).startsWith("Verdict"));
		assertThat(text).contains("FAIL  unsupported keyword is HTTP 400: HTTP 200: <script>x</script>")
				.contains("Not run on this machine").contains("cpu.live.tinyllama").contains("NOT RUN")
				.doesNotContain("json_schema answer parses");
		assertThat(text.lines()).allSatisfy(l -> assertThat(l.length()).isLessThanOrEqualTo(SummaryText.WIDTH));
		assertThat(text).contains("      median 371, min 368, max 374, n 3")
				.contains("  CPU, 128 tokens *         70.2            23.1");
		assertThat(text.indexOf("Attention")).isLessThan(text.indexOf("Checks"));
	}

	@Test
	void theHtmlReportIsSelfContainedEscapedAndOpensWhatFailed() {
		String html = HtmlReport.render(summary);
		assertThat(html).startsWith("<!doctype html>").contains("Needs attention")
				.contains("&lt;script&gt;x&lt;/script&gt;").doesNotContain("<script")
				.doesNotContain("http://").doesNotContain("https://").doesNotContain(" src=");
		int grammar = html.indexOf("<span class=\"no\">FAIL");
		assertThat(html.lastIndexOf("<details open>", grammar)).isGreaterThan(html.lastIndexOf("<details>", grammar));
		assertThat(html).contains("HTTP 200: 1. Red 2. Blue");
	}

	/** How much other programs used is said for the run, for each probe, and beside a busy GPU; never which ones. */
	/** A tester's {@code JUNO_MMQ=off} changes every GPU figure of the run, so the summary says it. */
	@Test
	void howTheGpuProbesHoldWeightsIsAHostLine() {
		assertThat(summary.host()).contains(new RunSummary.HostLine("GPU weights", "FP16: --mmq off"));
	}

	@Test
	void otherProgramsLoadIsAHostLineAProbeNoteAndTheBusyGpusAmounts() {
		assertThat(summary.host()).contains(new RunSummary.HostLine("Other load", "other programs used 12.3% of the CPU"
				+ " and 4% of the GPU, and held up to 616 MiB of GPU memory and 14.5 GiB of RAM, while the probes ran"));
		assertThat(summary.attention()).anySatisfy(a -> assertThat(a).endsWith(
				": another program used the GPU while it ran (other programs: 4% of the GPU, 616 MiB of GPU memory)."));
		assertThat(HtmlReport.render(summary)).contains("Other programs used 12.3% of the CPU and 4% of the GPU, and"
				+ " held 616 MiB of GPU memory and 14.5 GiB of RAM.");
		assertThat(SummaryText.render(summary)).contains("  Other load other programs used 12.3% of the CPU");
	}

	/** A reading kept noisy by a busy GPU is one attention line, with the GPU amounts beside its cause. */
	@Test
	void aBusyGpuThatKeptAReadingNoisyIsOneAttentionLine() throws Exception {
		Checkpoint cp = Checkpoint.start("quick", List.of("cpu.throughput.tinyllama.128"), List.of(), "20261204T213228Z")
				.with(new ProbeOutcome("cpu.throughput.tinyllama.128", ProbeOutcome.NOISY, 31_000, 3,
						"attempt 1 re-run: another program used the GPU. attempt 2 re-run: another program used the GPU."
								+ " still: other processes used 5.9% of the CPU; another program used the GPU",
						0.059, 0, true, new OtherLoad(0, 545, 15872)));
		Manifest m = new Manifest(1, "run", "0.1.2", COMMIT, false, "sha", "quick", cp.selected(), "20261204T213228Z",
				"20261204T214818Z", Map.of());
		RunSummary s = RunSummary.of(m, HostFixtures.cuda256(), cp, List.of(), run.resolve(RunSession.PROBES_DIR));
		assertThat(s.attention()).filteredOn(a -> a.contains("GPU")).singleElement().satisfies(a -> assertThat(a)
				.endsWith(" stayed noisy after its re-runs: other processes used 5.9% of the CPU; another program used"
						+ " the GPU (other programs: 0% of the GPU, 545 MiB of GPU memory)"));
	}

	/** Re-runs for the same cause are said once, their numbers in order. */
	@Test
	void reRunReasonsThatDifferOnlyInTheirNumbersAreSaidOnce() {
		assertThat(RunSummary.reRunReasons("attempt 1 re-run: other processes used 12.0% of the CPU. attempt 2 re-run:"
				+ " other processes used 5.4% of the CPU. ")).isEqualTo("other processes used 12.0%, then 5.4%, of the CPU");
	}

	@Test
	void reRunReasonsAreReadFromTheRunnersNote() {
		assertThat(RunSummary.reRunReasons("attempt 1 re-run: generation t/s spread 18% > 15%. attempt 2 re-run:"
				+ " other processes used 7.5% of the CPU. other GPU processes: x. ")).isEqualTo(
						"generation t/s spread 18% > 15%; other processes used 7.5% of the CPU");
	}
}
