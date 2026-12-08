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

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

/** The console lines of a run and the plain log beside them. */
class ProgressLinesTest {

	private static final ConsoleStyle COLOR = new ConsoleStyle(true, true, true);
	private static final ConsoleStyle PLAIN = ConsoleStyle.PLAIN;

	private static String visible(String s) {
		return s.replaceAll("\u001b\\[[0-9;]*[A-Za-z]", "");
	}

	/** The live block redraws in place, which works only while neither of its lines wraps on an 80-column terminal. */
	@Test
	void theLiveBlockFitsEightyColumnsEvenForTheLongestTitle() {
		Probe longest = ProbeCatalog.all().stream()
				.max((a, b) -> Integer.compare(a.title().length(), b.title().length())).orElseThrow();
		assertThat(visible(ProgressLines.running(longest, 3599, COLOR)).length()).isLessThanOrEqualTo(79);
		assertThat(visible(ProgressLines.status(0.76, 17, 91, 3599, 5400, COLOR)).length()).isLessThanOrEqualTo(79);
	}

	/**
	 * Titles cut to the column must still tell apart the probes that differ only at the end (CPU against CUDA,
	 * CPU against GPU): a quick run printed two identical "Live checks 1 to 10 on TinyLlama, every check..." lines.
	 */
	@Test
	void titlesCutToTheColumnKeepTheirEnding() {
		for (String[] pair : new String[][] { { "cpu.live.tinyllama", "gpu.live.tinyllama" },
				{ "long-prompt.tinyllama", "gpu.long-prompt.tinyllama" } }) {
			String a = ProgressLines.finished(ProbeCatalog.byId(pair[0]).title(), ProbeOutcome.PASS, 1000, "", PLAIN);
			String b = ProgressLines.finished(ProbeCatalog.byId(pair[1]).title(), ProbeOutcome.PASS, 1000, "", PLAIN);
			assertThat(a).isNotEqualTo(b);
			assertThat(a.length()).isEqualTo(b.length());
		}
		assertThat(SummaryText.fitMiddle("Prompts of 128, 512 and 2048 tokens, both schedules, CPU", 48))
				.isEqualTo("Prompts of 128, 512 and ... both schedules, CPU");
		assertThat(SummaryText.fitMiddle(ProbeCatalog.byId("gpu.kernel-timing").title(), 48))
				.isEqualTo("Longest single GPU ... display-driver watchdog");
		assertThat(SummaryText.fitMiddle("Live checks 1 to 10 on TinyLlama, every check and node on CUDA", 48))
				.endsWith("node on CUDA").hasSizeLessThanOrEqualTo(48);
		assertThat(SummaryText.fitMiddle("short", 48)).isEqualTo("short");
	}

	@Test
	void theBarFillsInProportionAndFallsBackToAsciiOffUtf8() {
		assertThat(ProgressLines.bar(0.5, PLAIN)).isEqualTo("#".repeat(12) + "-".repeat(12));
		assertThat(visible(ProgressLines.bar(0.25, COLOR))).isEqualTo("▓".repeat(6) + "░".repeat(18));
		assertThat(ProgressLines.status(0.76, 7, 11, 722, 240, PLAIN))
				.isEqualTo(" ".repeat(9) + "#".repeat(18) + "-".repeat(6) + "   76%  7/11  12:02 elapsed  4 min left");
	}

	@Test
	void plainLinesCarryNoEscapeSequences() {
		Probe p = ProbeCatalog.byId("gpu.throughput.tinyllama.2048");
		assertThat(ProgressLines.running(p, 35, PLAIN)).doesNotContain("\u001b")
				.isEqualTo("  RUN    GPU throughput, TinyLlama, 2048-token prompt       0:35  keep idle");
		assertThat(ProgressLines.running(p, 35, COLOR)).contains("\u001b[");
	}

	@Test
	void aFinishedLineSaysWhatIsWorthKnowing() {
		ProbeReport failed = new ProbeReport("grammar.tinyllama", ProbeKind.CHECK, false,
				List.of(new ProbeReport.Check("a", true, ""), new ProbeReport.Check("unsupported keyword is HTTP 400",
						false, "HTTP 200")),
				List.of(), Map.of());
		ProbeOutcome fail = new ProbeOutcome("grammar.tinyllama", ProbeOutcome.FAIL, 48_000, 1, "", 0, 0, false);
		assertThat(ProgressLines.finished("Grammar", fail.status(), fail.wallMillis(),
				ProgressLines.detail(fail, failed, PLAIN), PLAIN))
				.isEqualTo("  FAIL   " + String.format("%-48s", "Grammar")
						+ "   0:48  1/2, failed: unsupported keyword is HTTP 400");
		ProbeOutcome reRun = new ProbeOutcome("x", ProbeOutcome.DONE, 446_000, 2,
				"attempt 1 re-run: generation t/s spread 18% > 15%.", 0, 0, true);
		assertThat(ProgressLines.detail(reRun, null, PLAIN))
				.isEqualTo("re-run once: generation t/s spread 18% > 15%; another program used the GPU");
		ProbeOutcome crash = new ProbeOutcome("x", ProbeOutcome.ERROR, 1_000, 1, "exit code 1; see probes/x.log", 0, 0,
				false);
		assertThat(ProgressLines.detail(crash, null, PLAIN)).isEqualTo("exit code 1; see probes/x.log");
	}

	/** A noisy reading whose cause is the busy GPU says so once. */
	@Test
	void aBusyGpuThatKeptAReadingNoisyIsSaidOnce() {
		ProbeOutcome noisy = new ProbeOutcome("x", ProbeOutcome.NOISY, 31_000, 3,
				"attempt 1 re-run: other processes used 5.4% of the CPU; another program used the GPU. attempt 2"
						+ " re-run: other processes used 5.5% of the CPU; another program used the GPU. still: other"
						+ " processes used 5.9% of the CPU; another program used the GPU",
				0.059, 0, true);
		assertThat(ProgressLines.detail(noisy, null, PLAIN))
				.isEqualTo("still noisy: other processes used 5.9% of the CPU; another program used the GPU");
	}

	@Test
	void theLogKeepsTheTextAndDropsColorsCursorMovesAndCarriageReturns() {
		ByteArrayOutputStream file = new ByteArrayOutputStream();
		PrintStream log = new PrintStream(new PlainLogStream(file), true, StandardCharsets.UTF_8);
		log.print("\r\u001b[K\u001b[1A\r\u001b[K  \u001b[1;32mPASS \u001b[0m  title  \u001b[2m0:38\u001b[0m\n");
		assertThat(file.toString(StandardCharsets.UTF_8)).isEqualTo("  PASS   title  0:38\n");
	}
}
