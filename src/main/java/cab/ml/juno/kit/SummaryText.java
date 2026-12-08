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
 * {@code SUMMARY.txt}: a {@link RunSummary} as plain text within {@link #WIDTH} columns. Verdict and attention first,
 * then the host, one line per probe with failing checks spelled out under it, the measurement tables, and the probes
 * not run grouped by reason. Passing checks are counted; their details are in {@code report.html} and the JSON.
 */
final class SummaryText {

	static final int WIDTH = 100;
	private static final int TITLE_WIDTH = 60;

	private SummaryText() {
	}

	static String render(RunSummary s) {
		StringBuilder b = new StringBuilder();
		b.append(s.heading()).append('\n').append("=".repeat(s.heading().length())).append('\n');
		field(b, "Host", s.hostTitle());
		field(b, "Run", s.when());
		field(b, "Juno", s.juno());
		field(b, "Verdict", s.verdict());

		if (!s.attention().isEmpty()) {
			b.append("\nAttention\n");
			for (String a : s.attention())
				wrap(b, a, "  - ", "    ");
		}

		b.append("\nHost\n");
		for (RunSummary.HostLine h : s.host())
			wrap(b, h.value(), String.format(Locale.ROOT, "  %-10s ", h.label()), " ".repeat(13));

		List<RunSummary.Entry> all = new ArrayList<>(s.checks());
		all.addAll(s.readings());
		int w = titleWidth(all);
		if (!s.checks().isEmpty()) {
			b.append('\n').append(String.format(Locale.ROOT, "%-" + (w + 2) + "s  %-7s  %-7s  %s%n", "Checks", "Result",
					"Checks", "Time"));
			for (RunSummary.Entry e : s.checks()) {
				String count = e.checks().isEmpty() ? "" : e.passedChecks() + "/" + e.checks().size();
				List<String> title = lines(e.title(), w);
				b.append(String.format(Locale.ROOT, "  %-" + w + "s  %-7s  %-7s  %s", title.get(0), e.status(), count,
						e.time()).stripTrailing()).append('\n');
				for (String more : title.subList(1, title.size()))
					b.append("    ").append(more).append('\n');
				details(b, e);
			}
		}

		if (!s.readings().isEmpty()) {
			b.append('\n')
					.append(String.format(Locale.ROOT, "%-" + (w + 2) + "s  %-7s  %s%n", "Measurements", "Result", "Time"));
			for (RunSummary.Entry e : s.readings()) {
				List<String> title = lines(e.title(), w);
				b.append(String.format(Locale.ROOT, "  %-" + w + "s  %-7s  %s", title.get(0), e.status(), e.time())
						.stripTrailing()).append('\n');
				for (String more : title.subList(1, title.size()))
					b.append("    ").append(more).append('\n');
				details(b, e);
			}
		}

		for (RunSummary.Table t : s.tables())
			table(b, t);

		if (!s.skipped().isEmpty()) {
			b.append("\nNot run on this machine\n");
			for (RunSummary.SkipGroup g : s.skipped()) {
				wrap(b, g.reason() + ": " + g.ids().size() + (g.ids().size() == 1 ? " probe" : " probes"), "  ", "    ");
				wrap(b, String.join(", ", g.ids()), "    ", "    ");
			}
		}

		b.append("\nRaw data: probes/<id>.json; logs: probes/<id>.log. Nothing was uploaded.\n");
		return b.toString();
	}

	/** Failing checks, or the runner's note for a probe that did not finish, indented under the probe's line. */
	private static void details(StringBuilder b, RunSummary.Entry e) {
		for (RunSummary.CheckLine c : e.checks())
			if (!c.passed())
				wrap(b, c.name() + (c.detail().isEmpty() ? "" : ": " + clip(c.detail(), 300)), "      FAIL  ",
						" ".repeat(12));
		if (e.outcome() != null && e.outcome().attempts() > 1)
			wrap(b, "re-run " + RunSummary.times(e.outcome().attempts() - 1)
					+ ": " + RunSummary.reRunReasons(e.outcome().note()), "      ", "      ");
		else if (e.bad() && e.outcome() != null && !e.outcome().note().isEmpty() && e.checks().stream()
				.allMatch(RunSummary.CheckLine::passed))
			wrap(b, e.outcome().note(), "      ", "      ");
	}

	private static void table(StringBuilder b, RunSummary.Table t) {
		int n = t.columns().size();
		int[] w = new int[n];
		for (int i = 0; i < n; i++)
			w[i] = t.columns().get(i).length();
		for (List<String> row : t.rows())
			for (int i = 0; i < n && i < row.size(); i++)
				w[i] = Math.max(w[i], row.get(i).length());
		b.append('\n');
		wrap(b, t.title(), "", "  ");
		int total = 2;
		for (int x : w)
			total += x + 2;
		if (total - 2 <= WIDTH) {
			b.append(row(t.columns(), w)).append('\n');
			for (List<String> r : t.rows())
				b.append(row(r, w)).append('\n');
		} else {
			// Too wide for the page: each row's name on its own lines, its numbers labelled under it.
			for (List<String> r : t.rows()) {
				wrap(b, r.get(0), "  ", "    ");
				StringBuilder values = new StringBuilder();
				for (int i = 1; i < r.size() && i < t.columns().size(); i++)
					if (!r.get(i).isEmpty())
						values.append(values.length() == 0 ? "" : ", ").append(t.columns().get(i).toLowerCase(Locale.ROOT))
								.append(' ').append(r.get(i));
				wrap(b, values.toString(), "      ", "      ");
			}
		}
		if (!t.note().isEmpty())
			wrap(b, t.note(), "  ", "  ");
	}

	private static String row(List<String> cells, int[] w) {
		StringBuilder r = new StringBuilder(" ");
		for (int i = 0; i < w.length; i++) {
			String c = i < cells.size() ? cells.get(i) : "";
			r.append(' ').append(' ');
			r.append(i == 0 ? String.format(Locale.ROOT, "%-" + w[i] + "s", c)
					: String.format(Locale.ROOT, "%" + w[i] + "s", c));
		}
		return r.substring(1).stripTrailing();
	}

	private static void field(StringBuilder b, String label, String value) {
		wrap(b, value, String.format(Locale.ROOT, "%-9s", label), " ".repeat(9));
	}

	private static int titleWidth(List<RunSummary.Entry> entries) {
		int w = 0;
		for (RunSummary.Entry e : entries)
			w = Math.max(w, e.title().length());
		return Math.min(w, TITLE_WIDTH);
	}

	/** {@code s} in lines of at most {@code width} characters, broken between words where it can be. */
	static List<String> lines(String s, int width) {
		List<String> out = new ArrayList<>();
		String rest = s;
		while (rest.length() > width) {
			int cut = rest.lastIndexOf(' ', width);
			if (cut <= 0)
				cut = width;
			out.add(rest.substring(0, cut).stripTrailing());
			rest = rest.substring(cut).strip();
		}
		out.add(rest);
		return out;
	}

	/**
	 * {@code s} within {@code width} characters, its middle cut out between words and marked {@code ...}, so the
	 * beginning and the ending stay: probes differing only at the end ({@code ..., CPU} and {@code ..., GPU}) stay
	 * apart.
	 */
	static String fitMiddle(String s, int width) {
		if (s.length() <= width)
			return s;
		int budget = width - 5;
		int from = s.length() - budget / 2;
		if (s.charAt(from - 1) != ' ') {
			// The ending starts inside a word: move to that word's start or to the next word, whichever costs less.
			int back = s.lastIndexOf(' ', from - 1) + 1;
			int next = s.indexOf(' ', from);
			int costBack = back > 0 ? from - back : Integer.MAX_VALUE;
			int costNext = next >= 0 ? next + 1 - from : Integer.MAX_VALUE;
			if (Math.min(costBack, costNext) <= budget / 4)
				from = costBack <= costNext ? back : next + 1;
		}
		int head = budget - (s.length() - from);
		int wordEnd = s.indexOf(' ', head);
		if (s.charAt(head) != ' ' && wordEnd > 0 && wordEnd - head <= 3) {
			// The beginning ends three letters or fewer short of a word's end: finish the word, shorten the ending.
			int next = s.indexOf(' ', from + wordEnd - head);
			if (next > 0 && s.length() - next - 1 >= budget / 4) {
				from = next + 1;
				head = budget - (s.length() - from);
			}
		}
		String start = s.substring(0, head);
		int space = start.lastIndexOf(' ');
		if (s.charAt(head) != ' ' && space > head / 2)
			start = start.substring(0, space);
		return start.stripTrailing() + " ... " + s.substring(from).strip();
	}

	/** {@code s} cut to {@code width} characters, the cut marked with {@code ...}. */
	static String fit(String s, int width) {
		return s.length() <= width ? s : s.substring(0, width - 3) + "...";
	}

	private static String clip(String s, int max) {
		return s.length() <= max ? s : s.substring(0, max - 3) + "...";
	}

	/** Appends {@code text} wrapped at word boundaries within {@link #WIDTH}, each line ending in a newline. */
	static void wrap(StringBuilder b, String text, String first, String next) {
		List<String> lines = new ArrayList<>();
		StringBuilder line = new StringBuilder(first);
		int start = line.length();
		for (String word : text.split(" ")) {
			if (word.isEmpty())
				continue;
			if (line.length() > start && line.length() + 1 + word.length() > WIDTH) {
				lines.add(line.toString());
				line = new StringBuilder(next);
				start = line.length();
			}
			if (line.length() > start)
				line.append(' ');
			line.append(word);
		}
		lines.add(line.toString());
		for (String l : lines)
			b.append(l.stripTrailing()).append('\n');
	}
}
