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

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The console lines of a run, as pure functions of what they show. Each line stays within 80 columns before its
 * detail, so the live block can redraw in place on any terminal:
 *
 * <pre>
 *   DONE   CPU throughput, TinyLlama, 512-token prompt        7:26  re-run once: generation t/s spread 18% &gt; 15%
 *   RUN    GPU throughput, TinyLlama, 2048-token prompt       0:35  keep idle
 *          ##################------  76%  7/11  12:02 elapsed  4 min left
 * </pre>
 */
final class ProgressLines {

	static final int TITLE = 48;
	static final int BAR = 24;
	private static final String INDENT = " ".repeat(9);

	private ProgressLines() {
	}

	/** The live block's first line: the probe running, its time so far, and what the tester may do meanwhile. */
	static String running(Probe p, double probeSeconds, ConsoleStyle s) {
		return "  " + s.status("RUN") + "  " + s.bold(pad(SummaryText.fitMiddle(p.title(), TITLE))) + "  "
				+ s.dim(String.format(Locale.ROOT, "%5s", Progress.clock(probeSeconds))) + "  " + s.warn(hint(p));
	}

	/** The live block's second line: the whole run's bar, its share done, position, elapsed time and time left. */
	static String status(double fraction, int index, int total, double elapsedSeconds, double leftSeconds,
			ConsoleStyle s) {
		double f = Math.max(0, Math.min(1, fraction));
		return INDENT + bar(f, s) + String.format(Locale.ROOT, "  %3d%%  ", Math.round(f * 100))
				+ s.dim(index + "/" + total + "  " + Progress.clock(elapsedSeconds) + " elapsed  ") + left(leftSeconds);
	}

	static String bar(double fraction, ConsoleStyle s) {
		int filled = (int) Math.round(Math.max(0, Math.min(1, fraction)) * BAR);
		String on = s.unicode() ? "▓" : "#";
		String off = s.unicode() ? "░" : "-";
		return s.filled(on.repeat(filled)) + s.dim(off.repeat(BAR - filled));
	}

	/** A finished probe: status, title, time, and what is worth knowing about it ({@link #detail}). */
	static String finished(String title, String status, long wallMillis, String detail, ConsoleStyle s) {
		String line = "  " + s.status(status) + "  " + pad(SummaryText.fitMiddle(title, TITLE)) + "  "
				+ s.dim(String.format(Locale.ROOT, "%5s", Progress.clock(wallMillis / 1000.0)));
		return detail.isEmpty() ? line : line + "  " + detail;
	}

	/** Without a live terminal: one line as a probe starts, with its expected time. */
	static String startedPlain(Probe p, int index, int total, double expectedSeconds) {
		return String.format(Locale.ROOT, "  [%d/%d] %s: about %s, %s", index, total, p.title(),
				Progress.minutes(expectedSeconds),
				p.kind() == ProbeKind.READING ? "keep the computer idle" : "light use is fine");
	}

	/**
	 * Passed checks out of all, the first failing check, the re-run reasons, the runner's note for a probe that did
	 * not finish, and GPU interference; {@code report} may be {@code null}.
	 */
	static String detail(ProbeOutcome o, ProbeReport report, ConsoleStyle s) {
		List<String> parts = new ArrayList<>();
		if (report != null && !report.checks().isEmpty()) {
			long passed = report.checks().stream().filter(ProbeReport.Check::passed).count();
			String count = passed + "/" + report.checks().size();
			ProbeReport.Check failed = report.checks().stream().filter(c -> !c.passed()).findFirst().orElse(null);
			parts.add(failed == null ? s.dim(count)
					: s.bad(count + ", failed: " + SummaryText.fit(RunSummary.oneLine(failed.name()), 70)));
		}
		boolean unfinished = o.status().equals(ProbeOutcome.ERROR) || o.status().equals(ProbeOutcome.TIMEOUT);
		String why = unfinished ? o.note()
				: o.status().equals(ProbeOutcome.NOISY) ? "still noisy: " + o.note().replaceFirst("^.*still: ", "")
				: o.attempts() > 1
						? "re-run " + RunSummary.times(o.attempts() - 1) + ": " + RunSummary.reRunReasons(o.note())
						: "";
		if (!why.isEmpty())
			parts.add(unfinished ? s.bad(why) : s.warn(why));
		if (o.gpuBusy() && !why.contains(NoiseRule.GPU_CAUSE))
			parts.add(s.warn(NoiseRule.GPU_CAUSE));
		return String.join(s.dim("; "), parts);
	}

	static String left(double seconds) {
		return Progress.minutes(Math.max(0, seconds)) + " left";
	}

	private static String hint(Probe p) {
		return p.kind() == ProbeKind.READING ? "keep idle" : "light use ok";
	}

	private static String pad(String s) {
		return String.format(Locale.ROOT, "%-" + TITLE + "s", s);
	}
}
