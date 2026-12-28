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

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.LocalDateTime;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * One run's results arranged for reading: the verdict, what needs attention, the host, one entry per selected probe,
 * the measurement tables and the probes not run, grouped by reason. {@code SUMMARY.txt} ({@link SummaryText}) and
 * {@code report.html} ({@link HtmlReport}) render the same summary, so they never disagree.
 *
 * @param attention the items a reader should see before any detail: failures, crashes, noisy or re-run readings, a
 *                  run on battery, GPU interference, probes not run
 * @param checks    the check probes, in run order
 * @param readings  the reading probes, in run order
 * @param tables    the measurements, formatted to three significant digits; the first column names the row
 */
record RunSummary(String heading, String hostTitle, String when, String juno, Counts counts, List<String> attention,
		List<HostLine> host, List<Entry> checks, List<Entry> readings, List<Table> tables, List<SkipGroup> skipped) {

	/** The status of a selected probe that never ran: the run stopped first. */
	static final String NOT_RUN = "NOT RUN";

	RunSummary {
		attention = List.copyOf(attention);
		host = List.copyOf(host);
		checks = List.copyOf(checks);
		readings = List.copyOf(readings);
		tables = List.copyOf(tables);
		skipped = List.copyOf(skipped);
	}

	/** How many probes ended which way; {@code reRuns} counts finished probes that needed more than one attempt. */
	record Counts(int passed, int failed, int measured, int noisy, int reRuns, int errors, int notRun, int skipped) {
	}

	record HostLine(String label, String value) {
	}

	record CheckLine(String name, boolean passed, String detail) {
	}

	/** One selected probe; {@code outcome} is {@code null} when it never ran. */
	record Entry(String id, String title, ProbeOutcome outcome, List<CheckLine> checks) {

		Entry {
			checks = List.copyOf(checks);
		}

		String status() {
			return outcome == null ? NOT_RUN : outcome.status();
		}

		/** Failed, crashed, timed out or never ran. */
		boolean bad() {
			return switch (status()) {
			case ProbeOutcome.FAIL, ProbeOutcome.ERROR, ProbeOutcome.TIMEOUT, NOT_RUN -> true;
			default -> false;
			};
		}

		long passedChecks() {
			return checks.stream().filter(CheckLine::passed).count();
		}

		String time() {
			return outcome == null ? "" : Progress.clock(outcome.wallMillis() / 1000.0);
		}
	}

	/** A table formatted for reading; the first column is text, the others are numbers. */
	record Table(String title, String note, List<String> columns, List<List<String>> rows) {

		Table {
			columns = List.copyOf(columns);
			rows = rows.stream().map(List::copyOf).toList();
		}
	}

	record SkipGroup(String reason, List<String> ids, List<String> titles) {

		SkipGroup {
			ids = List.copyOf(ids);
			titles = List.copyOf(titles);
		}
	}

	/** The verdict as one sentence, e.g. {@code 4 checks passed, 0 failed; 7 measurements, all stable}. */
	String verdict() {
		Counts c = counts;
		List<String> parts = new ArrayList<>();
		if (!checks.isEmpty())
			parts.add(c.passed() + plural(c.passed(), " check", " checks") + " passed, " + c.failed() + " failed");
		if (!readings.isEmpty())
			parts.add(c.measured() + plural(c.measured(), " measurement", " measurements")
					+ (c.noisy() > 0 ? ", " + c.noisy() + " still noisy" : c.measured() > 0 ? ", all stable" : ""));
		if (c.errors() > 0)
			parts.add(c.errors() + plural(c.errors(), " probe", " probes") + " crashed or timed out");
		if (c.notRun() > 0)
			parts.add(c.notRun() + plural(c.notRun(), " selected probe", " selected probes") + " did not run");
		if (c.skipped() > 0)
			parts.add(c.skipped() + plural(c.skipped(), " probe", " probes") + " not run on this machine");
		return String.join("; ", parts);
	}

	// ── building ────────────────────────────────────────────────────────────

	private static final Pattern WIDTH_READING = Pattern.compile("^(.+?) threads (\\d+) (\\d+)-bit$");
	private static final Pattern RE_RUN_REASON = Pattern.compile("attempt \\d+ re-run: (.*?)\\.(?=\\s|$)");
	private static final Pattern NUMBER = Pattern.compile("\\d+(?:\\.\\d+)?%?");
	private static final String PREFILL = "prefill t/s";
	private static final String GENERATION = "generation t/s";
	private static final String ALLOCATION = "generation allocation per token in recording";

	/** A selected probe with what its run left behind; {@code probe} and {@code report} may be {@code null}. */
	private record Loaded(Entry entry, Probe probe, ProbeReport report) {
	}

	static RunSummary of(Manifest m, HostInfo host, Checkpoint cp, List<Selection.Skip> skipped, Path probesDir)
			throws IOException {
		List<Loaded> loaded = new ArrayList<>();
		for (String id : cp.selected()) {
			ProbeOutcome o = cp.done().stream().filter(d -> d.id().equals(id)).findFirst().orElse(null);
			Probe probe = catalogProbe(id);
			Path f = probesDir.resolve(id + ".json");
			ProbeReport r = Files.isRegularFile(f) ? Json.read(f, ProbeReport.class) : null;
			List<CheckLine> lines = new ArrayList<>();
			if (r != null)
				for (ProbeReport.Check c : r.checks())
					lines.add(new CheckLine(oneLine(c.name()), c.passed(), oneLine(c.detail())));
			loaded.add(new Loaded(new Entry(id, probe != null ? probe.title() : id, o, lines), probe, r));
		}
		List<Entry> checks = new ArrayList<>();
		List<Entry> readings = new ArrayList<>();
		for (Loaded l : loaded) {
			ProbeKind kind = l.probe() != null ? l.probe().kind() : l.report() != null ? l.report().kind() : ProbeKind.CHECK;
			(kind == ProbeKind.CHECK ? checks : readings).add(l.entry());
		}
		List<SkipGroup> groups = skipGroups(skipped);
		Counts counts = counts(checks, readings, skipped.size());
		return new RunSummary("Juno hardware validation kit " + m.kitVersion() + ", suite " + m.suite(),
				hostTitle(host), when(m.startedUtc(), m.finishedUtc()),
				shortCommit(m.junoCommit()) + (m.junoTreeDirty() ? " (modified tree)" : ""), counts,
				attention(m, host, checks, readings, groups), hostLines(host, cp.done()), checks, readings, tables(loaded),
				groups);
	}

	private static Probe catalogProbe(String id) {
		try {
			return ProbeCatalog.byId(id);
		} catch (IllegalArgumentException e) {
			return null;
		}
	}

	private static Counts counts(List<Entry> checks, List<Entry> readings, int skipped) {
		int passed = 0, failed = 0, measured = 0, noisy = 0, reRuns = 0, errors = 0, notRun = 0;
		for (Entry e : checks)
			switch (e.status()) {
			case ProbeOutcome.PASS -> passed++;
			case ProbeOutcome.FAIL -> failed++;
			case NOT_RUN -> notRun++;
			default -> errors++;
			}
		for (Entry e : readings)
			switch (e.status()) {
			case ProbeOutcome.DONE -> measured++;
			case ProbeOutcome.NOISY -> {
				measured++;
				noisy++;
			}
			case NOT_RUN -> notRun++;
			default -> errors++;
			}
		for (Entry e : checks)
			if (e.outcome() != null && e.outcome().attempts() > 1)
				reRuns++;
		for (Entry e : readings)
			if (e.outcome() != null && e.outcome().attempts() > 1)
				reRuns++;
		return new Counts(passed, failed, measured, noisy, reRuns, errors, notRun, skipped);
	}

	private static List<String> attention(Manifest m, HostInfo host, List<Entry> checks, List<Entry> readings,
			List<SkipGroup> skipped) {
		List<String> out = new ArrayList<>();
		List<Entry> all = new ArrayList<>(checks);
		all.addAll(readings);
		int notRun = 0;
		for (Entry e : all) {
			ProbeOutcome o = e.outcome();
			if (o == null) {
				notRun++;
				continue;
			}
			String amounts = OtherLoad.gpuAmounts(o.otherLoad());
			String gpuAmounts = amounts.isEmpty() ? "" : " (other programs: " + amounts + ")";
			boolean gpuSaid = false;
			switch (o.status()) {
			case ProbeOutcome.FAIL -> {
				CheckLine first = e.checks().stream().filter(c -> !c.passed()).findFirst().orElse(null);
				out.add(e.title() + " failed" + (first == null ? (o.note().isEmpty() ? "" : ": " + o.note())
						: ": " + first.name() + (first.detail().isEmpty() ? "" : " (" + first.detail() + ")")));
			}
			case ProbeOutcome.ERROR, ProbeOutcome.TIMEOUT -> out.add(e.title() + " did not finish ("
					+ o.status().toLowerCase(Locale.ROOT) + "): " + o.note());
			case ProbeOutcome.NOISY -> {
				String why = o.note().replaceFirst("^.*still: ", "");
				gpuSaid = o.gpuBusy() && why.contains(NoiseRule.GPU_CAUSE);
				out.add(e.title() + " stayed noisy after its re-runs: "
						+ (gpuSaid ? why.replace(NoiseRule.GPU_CAUSE, NoiseRule.GPU_CAUSE + gpuAmounts) : why));
			}
			default -> {
				if (o.attempts() > 1)
					out.add(e.title() + " was re-run " + times(o.attempts() - 1) + ": " + reRunReasons(o.note()));
			}
			}
			if (o.gpuBusy() && !gpuSaid)
				out.add(e.title() + ": " + NoiseRule.GPU_CAUSE + " while it ran" + gpuAmounts + ".");
		}
		if (notRun > 0)
			out.add(notRun + plural(notRun, " selected probe", " selected probes")
					+ " did not run: the run stopped before them. `resume <run folder>` runs them.");
		if (host.power().onBattery())
			out.add("The machine was on battery power" + (host.power().percent() >= 0
					? " (" + host.power().percent() + "%)" : "")
					+ " when the run started. Readings on battery are slower and noisier than on mains power.");
		if (m.junoTreeDirty())
			out.add("Juno's working tree had uncommitted changes: the results are not those of commit "
					+ shortCommit(m.junoCommit()) + ".");
		for (SkipGroup g : skipped)
			out.add(g.ids().size() + plural(g.ids().size(), " probe", " probes") + " not run on this machine: "
					+ g.reason() + ".");
		return out;
	}

	/**
	 * The reasons in a runner note such as {@code attempt 1 re-run: generation t/s spread 18% > 15%. }. Reasons of
	 * consecutive attempts that differ only in their one number are said once, the numbers in order: {@code other
	 * processes used 12.0%, then 5.4%, of the CPU}.
	 */
	static String reRunReasons(String note) {
		List<String> reasons = new ArrayList<>();
		Matcher m = RE_RUN_REASON.matcher(note);
		while (m.find())
			reasons.add(m.group(1));
		if (reasons.isEmpty())
			return note.trim();
		List<String> skeletons = new ArrayList<>();
		List<List<String>> numbers = new ArrayList<>();
		for (String r : reasons) {
			Matcher n = NUMBER.matcher(r);
			List<String> found = new ArrayList<>();
			while (n.find())
				found.add(n.group());
			String skeleton = found.size() == 1 ? NUMBER.matcher(r).replaceFirst("\0") : r;
			int last = skeletons.size() - 1;
			if (found.size() == 1 && last >= 0 && skeletons.get(last).equals(skeleton))
				numbers.get(last).add(found.get(0));
			else {
				skeletons.add(skeleton);
				numbers.add(new ArrayList<>(found.size() == 1 ? found : List.of()));
			}
		}
		List<String> out = new ArrayList<>();
		for (int i = 0; i < skeletons.size(); i++) {
			List<String> n = numbers.get(i);
			out.add(n.isEmpty() ? skeletons.get(i)
					: skeletons.get(i).replace("\0", n.size() == 1 ? n.get(0) : String.join(", then ", n) + ","));
		}
		return String.join("; ", out);
	}

	private static List<SkipGroup> skipGroups(List<Selection.Skip> skipped) {
		Map<String, List<Selection.Skip>> byReason = new LinkedHashMap<>();
		for (Selection.Skip s : skipped)
			byReason.computeIfAbsent(s.reason(), k -> new ArrayList<>()).add(s);
		List<SkipGroup> out = new ArrayList<>();
		byReason.forEach((reason, list) -> out.add(new SkipGroup(reason, list.stream().map(s -> s.probe().id()).toList(),
				list.stream().map(s -> s.probe().title()).toList())));
		return out;
	}

	// ── host ────────────────────────────────────────────────────────────────

	private static String hostTitle(HostInfo h) {
		String cpu = h.cpuModel() == null ? "unknown CPU"
				: h.cpuModel().replace("(R)", "").replace("(TM)", "").replaceAll("\\s+CPU\\b", "")
						.replaceAll("\\s*@.*$", "").replaceAll("^\\d+(st|nd|rd|th) Gen\\s+", "").trim();
		return h.gpus().isEmpty() ? cpu : cpu + ", " + h.gpus().get(0).displayName();
	}

	private static List<HostLine> hostLines(HostInfo h, List<ProbeOutcome> done) {
		List<HostLine> out = new ArrayList<>();
		out.add(new HostLine("CPU", h.cpuModel() + ", " + h.cores() + " cores, " + h.threads() + " threads"));
		out.add(new HostLine("Vectors", h.intVectorBits() + "-bit integer, " + h.floatVectorBits() + "-bit float"
				+ ("n/a".equals(h.useAvx()) || h.useAvx() == null ? "" : ", UseAVX " + h.useAvx())));
		out.add(new HostLine("RAM", String.format(Locale.ROOT, "%.1f GiB", h.ramBytes() / (double) (1L << 30))));
		if (h.gpus().isEmpty())
			out.add(new HostLine("GPU", "none reported"));
		for (HostInfo.Gpu g : h.gpus())
			out.add(new HostLine("GPU", g.displayName() + ", " + (g.memoryBytes() >> 20) + " MiB"
					+ (g.driver() == null || g.driver().isBlank() ? "" : ", driver " + g.driver())));
		out.add(new HostLine("Backends", "CUDA " + (h.cuda() ? "yes" : "no") + ", ROCm " + (h.rocm() ? "yes" : "no")));
		if (h.cuda() && h.backend().get("mmqEffective") != null)
			out.add(new HostLine("GPU weights", String.valueOf(h.backend().get("mmqEffective"))));
		out.add(new HostLine("OS", h.os() + " " + h.osVersion() + ", " + KitBootstrap.archName(h.arch())));
		Object vm = h.backend().get("java.vm.name");
		Object version = h.backend().get("java.version");
		Object vendor = h.backend().get("java.vendor");
		if (vm != null || version != null)
			out.add(new HostLine("Java", (vm == null ? "Java" : vm) + (version == null ? "" : " " + version)
					+ (vendor == null ? "" : " (" + vendor + ")")));
		HostInfo.Power p = h.power();
		out.add(new HostLine("Power", !p.hasBattery() ? "no battery"
				: (p.onBattery() ? "on battery" : "on mains") + (p.percent() >= 0 ? ", " + p.percent() + "%" : "")));
		out.add(new HostLine("JFR clock", JfrClockCheck.describe(h.clockSource(), JfrClockCheck.ratioOf(h.backend()))
				.replaceFirst("^JFR clock: ", "")));
		String others = otherLoad(done);
		if (!others.isEmpty())
			out.add(new HostLine("Other load", others));
		return out;
	}

	/**
	 * What other programs used while the probes ran: CPU and GPU as means weighted by each probe's time, memory as
	 * the largest of the probes' medians. Empty when no probe was sampled.
	 */
	static String otherLoad(List<ProbeOutcome> done) {
		double cpu = 0, cpuMillis = 0, gpu = 0, gpuMillis = 0;
		long gpuMiB = -1, ramMiB = -1;
		for (ProbeOutcome o : done) {
			OtherLoad l = o.otherLoad();
			if (o.wallMillis() <= 0 || (l.equals(OtherLoad.NONE) && o.otherCpuShare() == 0))
				continue;
			cpu += o.otherCpuShare() * o.wallMillis();
			cpuMillis += o.wallMillis();
			if (l.gpuPercent() >= 0) {
				gpu += l.gpuPercent() * (double) o.wallMillis();
				gpuMillis += o.wallMillis();
			}
			gpuMiB = Math.max(gpuMiB, l.gpuMiB());
			ramMiB = Math.max(ramMiB, l.ramMiB());
		}
		if (cpuMillis == 0)
			return "";
		OtherLoad run = new OtherLoad(gpuMillis == 0 ? -1 : (int) Math.round(gpu / gpuMillis), gpuMiB, ramMiB);
		return "other programs " + OtherLoad.amounts(cpu / cpuMillis, run, true) + ", while the probes ran";
	}

	private static String when(String startedUtc, String finishedUtc) {
		try {
			LocalDateTime a = LocalDateTime.parse(startedUtc, KitBootstrap.UTC_STAMP);
			LocalDateTime b = LocalDateTime.parse(finishedUtc, KitBootstrap.UTC_STAMP);
			String end = a.toLocalDate().equals(b.toLocalDate()) ? hhmm(b) : day(b) + " " + hhmm(b);
			return day(a) + " " + hhmm(a) + " to " + end + " UTC ("
					+ Progress.clock(Duration.between(a, b).toSeconds()) + ")";
		} catch (DateTimeParseException | NullPointerException e) {
			return startedUtc + " to " + finishedUtc;
		}
	}

	private static String day(LocalDateTime t) {
		return String.format(Locale.ROOT, "%04d-%02d-%02d", t.getYear(), t.getMonthValue(), t.getDayOfMonth());
	}

	private static String hhmm(LocalDateTime t) {
		return String.format(Locale.ROOT, "%02d:%02d", t.getHour(), t.getMinute());
	}

	private static String shortCommit(String commit) {
		return commit == null ? "unknown" : commit.length() > 12 ? commit.substring(0, 12) : commit;
	}

	// ── tables ──────────────────────────────────────────────────────────────

	private static List<Table> tables(List<Loaded> loaded) {
		List<Table> out = new ArrayList<>();
		Map<String, List<Loaded>> throughput = new LinkedHashMap<>();
		for (Loaded l : loaded)
			if (l.report() != null && reading(l.report(), PREFILL) != null && reading(l.report(), GENERATION) != null)
				throughput.computeIfAbsent(modelTitle(l.probe()), k -> new ArrayList<>()).add(l);
		throughput.forEach((model, rows) -> out.add(throughputTable(model, rows)));
		for (Loaded l : loaded) {
			if (l.report() == null || l.report().readings().isEmpty() || throughput.values().stream()
					.anyMatch(rows -> rows.contains(l)))
				continue;
			List<ProbeReport.Reading> rest = new ArrayList<>(l.report().readings());
			Table widths = widthTable(l, rest);
			if (widths != null)
				out.add(widths);
			if (!rest.isEmpty())
				out.add(readingTable(l.entry().title(), rest));
		}
		return out;
	}

	private static Table throughputTable(String model, List<Loaded> rows) {
		boolean gpuMemory = rows.stream().anyMatch(l -> l.entry().outcome() != null
				&& l.entry().outcome().ownGpuPeakMiB() > 0);
		List<String> columns = new ArrayList<>(List.of("Backend, prompt", "Prefill t/s", "Generation t/s",
				"Alloc/token", "GC pause", "Spread"));
		if (gpuMemory)
			columns.add("GPU MiB");
		boolean reRun = false;
		boolean noisy = false;
		int reps = 0;
		List<List<String>> table = new ArrayList<>();
		for (Loaded l : rows) {
			ProbeReport r = l.report();
			ProbeReport.Reading prefill = reading(r, PREFILL);
			ProbeReport.Reading gen = reading(r, GENERATION);
			ProbeOutcome o = l.entry().outcome();
			boolean still = o != null && ProbeOutcome.NOISY.equals(o.status());
			boolean again = o != null && o.attempts() > 1 && !still;
			reRun |= again;
			noisy |= still;
			reps = Math.max(reps, gen.values().size());
			List<String> row = new ArrayList<>();
			row.add(backendAndPrompt(l) + (still ? " **" : again ? " *" : ""));
			row.add(num(prefill.median()));
			row.add(num(gen.median()));
			ProbeReport.Reading alloc = reading(r, ALLOCATION);
			row.add(alloc == null ? "-" : bytes(alloc.median()));
			row.add(gcPause(r));
			row.add(percent(NoiseRule.spread(prefill.values())) + " / " + percent(NoiseRule.spread(gen.values())));
			if (gpuMemory)
				row.add(o == null || o.ownGpuPeakMiB() <= 0 ? "-" : String.valueOf(o.ownGpuPeakMiB()));
			table.add(row);
		}
		String note = "Medians of " + reps + " repetitions. Spread is prefill / generation, (max - min) / median; a"
				+ " reading over " + Math.round(NoiseRule.MAX_SPREAD * 100) + "% is re-run, up to twice."
				+ (reRun ? " * re-run for noise, then stable." : "") + (noisy ? " ** still noisy after its re-runs." : "");
		return new Table("Throughput, " + model, note, columns, table);
	}

	private static String backendAndPrompt(Loaded l) {
		if (l.probe() == null)
			return l.entry().id();
		String backend = "true".equals(l.probe().args().get("gpu")) || l.probe().requirements().needsGpu() ? "GPU"
				: "CPU";
		String n = l.probe().args().get("nPrompt");
		return n == null ? backend : backend + ", " + n + " tokens";
	}

	private static String gcPause(ProbeReport r) {
		double max = 0;
		boolean any = false;
		for (ProbeReport.Reading rd : r.readings())
			if (rd.name().contains("GC pause"))
				for (double v : rd.values()) {
					any = true;
					max = Math.max(max, v);
				}
		return !any ? "-" : max == 0 ? "none" : "max " + num(max) + " ms";
	}

	/**
	 * {@code <matrix> threads <n> <bits>-bit} readings, one row per matrix and thread count, a column per width and
	 * the widest width's gain over the narrowest; the readings it uses are taken out of {@code rest}.
	 */
	private static Table widthTable(Loaded l, List<ProbeReport.Reading> rest) {
		Map<String, Map<Integer, Double>> rows = new LinkedHashMap<>();
		TreeSet<Integer> widths = new TreeSet<>();
		String unit = "";
		for (ProbeReport.Reading rd : List.copyOf(rest)) {
			Matcher m = WIDTH_READING.matcher(rd.name());
			if (!m.matches() || rd.values().isEmpty())
				continue;
			int bits = Integer.parseInt(m.group(3));
			widths.add(bits);
			rows.computeIfAbsent(m.group(1) + "\t" + m.group(2), k -> new LinkedHashMap<>()).put(bits, rd.median());
			unit = rd.unit();
			rest.remove(rd);
		}
		if (rows.isEmpty())
			return null;
		List<String> columns = new ArrayList<>(List.of("Matrix", "Threads"));
		for (int w : widths)
			columns.add(w + "-bit");
		boolean gain = widths.size() > 1;
		if (gain)
			columns.add(widths.last() + "-bit gain");
		List<List<String>> table = new ArrayList<>();
		rows.forEach((key, byWidth) -> {
			String[] k = key.split("\t");
			List<String> row = new ArrayList<>(List.of(k[0], k[1]));
			for (int w : widths)
				row.add(byWidth.containsKey(w) ? num(byWidth.get(w)) : "-");
			if (gain) {
				Double narrow = byWidth.get(widths.first());
				Double wide = byWidth.get(widths.last());
				row.add(narrow == null || wide == null || wide <= 0 ? "-"
						: String.format(Locale.ROOT, "%.2fx", narrow / wide));
			}
			table.add(row);
		});
		return new Table(l.entry().title() + " (" + unit + ")", "Medians; a gain above 1 means the wider vectors are"
				+ " faster.", columns, table);
	}

	private static Table readingTable(String title, List<ProbeReport.Reading> readings) {
		List<List<String>> rows = new ArrayList<>();
		boolean scored = readings.stream().anyMatch(ProbeReport.Reading::scored);
		for (ProbeReport.Reading rd : readings) {
			boolean b = rd.unit() != null && rd.unit().startsWith("B");
			List<String> row = new ArrayList<>();
			row.add(rd.name() + (b || rd.unit() == null || rd.unit().isEmpty() ? "" : " (" + rd.unit() + ")"));
			if (rd.values().isEmpty()) {
				row.addAll(List.of("-", "-", "-", "0"));
			} else {
				row.add(b ? bytes(rd.median()) : num(rd.median()));
				row.add(b ? bytes(rd.min()) : num(rd.min()));
				row.add(b ? bytes(rd.max()) : num(rd.max()));
				row.add(String.valueOf(rd.values().size()));
			}
			if (scored)
				row.add(rd.scored() && !rd.values().isEmpty() ? percent(NoiseRule.spread(rd.values())) : "");
			rows.add(row);
		}
		List<String> columns = new ArrayList<>(List.of("Reading", "Median", "Min", "Max", "n"));
		if (scored)
			columns.add("Spread");
		return new Table(title, "", columns, rows);
	}

	private static ProbeReport.Reading reading(ProbeReport r, String name) {
		for (ProbeReport.Reading rd : r.readings())
			if (rd.name().equals(name) && !rd.values().isEmpty())
				return rd;
		return null;
	}

	private static String modelTitle(Probe p) {
		if (p == null || p.models().isEmpty())
			return "the probe's model";
		try {
			return KitModels.byId(p.models().get(0)).title();
		} catch (IllegalArgumentException e) {
			return p.models().get(0);
		}
	}

	// ── formatting ──────────────────────────────────────────────────────────

	/** Three significant digits, no exponent: {@code 0.505}, {@code 6.59}, {@code 15.3}, {@code 410}, {@code 1454}. */
	static String num(double v) {
		if (Double.isNaN(v) || Double.isInfinite(v))
			return "-";
		if (v == 0)
			return "0";
		int integerDigits = (int) Math.floor(Math.log10(Math.abs(v))) + 1;
		return String.format(Locale.ROOT, "%." + Math.max(0, 3 - integerDigits) + "f", v);
	}

	/** Bytes in the largest binary unit that keeps the number at or above 1: {@code 407 KiB}. */
	static String bytes(double v) {
		String[] units = { "B", "KiB", "MiB", "GiB" };
		int u = 0;
		while (Math.abs(v) >= 1024 && u < units.length - 1) {
			v /= 1024;
			u++;
		}
		return num(v) + " " + units[u];
	}

	private static String percent(double share) {
		return Double.isNaN(share) ? "-" : String.format(Locale.ROOT, "%.1f%%", share * 100);
	}

	/** Text on one line: runs of white space, line breaks included, become one space. */
	static String oneLine(String s) {
		return s == null ? "" : s.replaceAll("\\s+", " ").trim();
	}

	/** {@code once}, {@code twice}, {@code 3 times}. */
	static String times(int n) {
		return n == 1 ? "once" : n == 2 ? "twice" : n + " times";
	}

	private static String plural(int n, String one, String many) {
		return n == 1 ? one : many;
	}
}
