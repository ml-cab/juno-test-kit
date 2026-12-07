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


import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.player.models.ModelStore;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import com.fasterxml.jackson.core.type.TypeReference;

import cab.ml.juno.player.AnsiSupport;

/**
 * The kit itself, started by {@link KitBootstrap} once the build is done: detects the machine, lets the
 * tester choose, calibrates and estimates, warns, runs the probes with a checkpoint after each, and packs
 * the scrubbed results into one zip. Nothing is uploaded.
 */
public final class KitMain {

	private KitMain() {
	}

	/** The console's encoding as the JVM saw it before {@link AnsiSupport} rewired the streams. */
	private static String consoleEncoding = System.getProperty("stdout.encoding");

	public static void main(String[] args) {
		consoleEncoding = System.getProperty("stdout.encoding");
		AnsiSupport.enable();
		int rc;
		try {
			rc = run(List.of(args), System.out, System.in);
		} catch (IllegalArgumentException e) {
			System.err.println(e.getMessage());
			rc = 2;
		} catch (Exception e) {
			e.printStackTrace();
			rc = 1;
		}
		System.exit(rc);
	}

	static int run(List<String> args, PrintStream console, InputStream stdin) throws Exception {
		Path root = Path.of(System.getProperty("juno.kit.root", ".")).toAbsolutePath().normalize();
		KitOptions o = KitOptions.parse(args, root);
		if (o.help()) {
			console.print(KitOptions.USAGE);
			return 0;
		}
		KitBootstrap.Privacy privacy = KitBootstrap.Privacy.fromSystem();
		ConsoleStyle style = ConsoleStyle.detect(o.noColor(), consoleEncoding);
		return switch (o.command()) {
		case "pack" -> pack(o, root, console, privacy, style);
		case "resume" -> resume(o, root, console, privacy, style);
		case "ingest" -> ingest(o, console, root);
		default -> fresh(o, root, console, stdin, privacy, style);
		};
	}

	// ── a new run ────────────────────────────────────────────────────────────

	private static int fresh(KitOptions o, Path root, PrintStream console, InputStream stdin,
			KitBootstrap.Privacy privacy, ConsoleStyle style) throws Exception {
		String[] commit = KitBootstrap.junoCommit(KitBootstrap.junoRoot(root));
		console.println(style.bold("juno-kit " + KitBootstrap.kitVersion(root)) + "  "
				+ style.dim("Juno " + commit[0] + (Boolean.parseBoolean(commit[1]) ? " (modified tree)" : "")));
		console.println("Detecting this machine...");
		HostInfo host = HostDetector.detect(existingAncestor(o.resultsRoot()));
		JvmLauncher.useClockOf(host);
		printHost(console, host, style);

		ModelStore store = KitModels.store(o.modelsDir(), o.cacheDir());
		List<Probe> catalog = ProbeCatalog.all();
		Map<String, Path> present = new LinkedHashMap<>();
		Set<String> missing = new LinkedHashSet<>();
		for (Probe p : catalog)
			for (String id : p.models()) {
				Path f = store.present(KitModels.byId(id));
				if (f != null)
					present.put(id, f);
				else
					missing.add(id);
			}
		// a missing model is available when its repository answers
		Map<String, Boolean> reachableRepos = new LinkedHashMap<>();
		Set<String> available = new LinkedHashSet<>(present.keySet());
		for (String id : missing) {
			String repo = KitModels.byId(id).repository();
			if (reachableRepos.computeIfAbsent(repo, r -> reachable(KitModels.CATALOG.repository(r).url() + "/")))
				available.add(id);
		}

		if (o.list()) {
			printList(console, catalog, host, available, present);
			return 0;
		}
		BufferedReader in = new BufferedReader(new InputStreamReader(stdin, StandardCharsets.UTF_8));
		boolean ask = System.console() != null && !o.yes() && !o.plan();
		String suite = o.suite() != null ? o.suite() : ask ? menu(console, in, catalog, host, available) : "quick";
		List<String> probeIds = o.probes();
		if (suite.equals("custom") && probeIds.isEmpty())
			probeIds = askProbes(console, in, catalog);

		Selection.Result planned = Selection.select(catalog, suite, probeIds, host, available, o.budget(), 1.0);
		if (o.plan()) {
			printPlan(console, suite, planned, present, o);
			return 0;
		}
		if (planned.selected().isEmpty()) {
			console.println("Nothing to run on this machine for suite " + suite + ".");
			printSkipped(console, planned.skipped());
			return 0;
		}

		String utc = nowUtc();
		Path runDir = o.resultsRoot().resolve(utc + "-" + suite);
		Files.createDirectories(runDir.resolve(RunSession.PROBES_DIR));
		try (PrintStream out = tee(console, runDir.resolve("kit.log"))) {
			Json.write(runDir.resolve("host.json"), host);
			out.println();
			out.println("Calibrating, about a minute. " + style.warn("Leave the computer idle."));
			ProbeOutcome calibration = new ProbeRunner(Map.of()).execute(ProbeCatalog.byId("calibration"), runDir);
			double scale = scale(runDir);
			Selection.Result sel = Selection.select(catalog, suite, probeIds, host, available, o.budget(), scale);
			long downloadBytes = downloadBytes(sel.selected(), present);
			long free = Files.getFileStore(existingAncestor(o.cacheDir())).getUsableSpace();
			if (downloadBytes > free) {
				out.printf(Locale.ROOT, "The downloads need %d MiB in %s and %d MiB are free. Free some space or pass"
						+ " --cache-dir.%n", downloadBytes >> 20, o.cacheDir(), free >> 20);
				return 2;
			}
			double rate = downloadBytes > 0 ? measureRate(sel.selected(), present) : 0;
			List<Probe> left = new ArrayList<>(sel.selected());
			left.removeIf(p -> p.id().equals("calibration"));
			Estimator.Range est = Estimator.estimate(left, scale, downloadBytes, rate);
			out.println(ProgressLines.finished("Calibration", calibration.status(), calibration.wallMillis(),
					style.dim(String.format(Locale.ROOT, "this machine takes %.2fx the reference host's time", scale)),
					style));
			out.println();
			out.println(style.bold("Suite " + suite + ":") + " " + sel.selected().size()
					+ (sel.selected().size() == 1 ? " probe" : " probes") + ", about "
					+ Progress.minutes(est.low().toSeconds()) + " to " + Progress.minutes(est.high().toSeconds()));
			printSkipGroups(out, sel.skipped(), style);
			warnings(out, host, sel.selected(), downloadBytes, style);
			if (!o.yes() && !confirm(out, in)) {
				out.println("Nothing run. The calibration reading is in " + runDir);
				return 0;
			}
			Json.write(runDir.resolve("skipped.json"), skipsToMaps(sel.skipped()));
			Json.write(runDir.resolve("estimate.json"), Map.of("lowSeconds", est.low().toSeconds(), "pointSeconds",
					est.point().toSeconds(), "highSeconds", est.high().toSeconds(), "scale", scale));
			Checkpoint cp = Checkpoint.start(suite, sel.selected().stream().map(Probe::id).toList(), o.raw(), utc)
					.with(calibration);
			cp.save(runDir);
			return execute(runDir, sel.selected(), cp, host, store, scale, out, console, style, privacy, root,
					sel.skipped());
		}
	}

	// ── ingest ───────────────────────────────────────────────────────────────

	private static int ingest(KitOptions o, PrintStream console, Path root) throws IOException {
		Path scratch = Files.createTempDirectory("juno-kit-ingest");
		try {
			Path draft = Ingest.run(o.runDir(), o.reference(), o.resultsRoot(), nowUtc(), scratch, o.referenceRun());
			console.println("Draft written: " + draft);
			recordTested(draft, root, console);
			console.println("Review its INDEX.md, then add README-row.md to the perf-compare README.");
			return 0;
		} finally {
			try (Stream<Path> s = Files.walk(scratch)) {
				for (Path p : s.sorted(Comparator.reverseOrder()).toList())
					Files.deleteIfExists(p);
			}
		}
	}

	// ── resume and pack ──────────────────────────────────────────────────────

	private static int resume(KitOptions o, Path root, PrintStream console, KitBootstrap.Privacy privacy,
			ConsoleStyle style) throws Exception {
		Path runDir = o.runDir();
		Checkpoint cp = Checkpoint.load(runDir);
		HostInfo host = Json.read(runDir.resolve("host.json"), HostInfo.class);
		JvmLauncher.useClockOf(host);
		KitOptions started = KitOptions.parse(cp.args(), root);
		List<Probe> selected = cp.selected().stream().map(ProbeCatalog::byId).toList();
		ModelStore store = KitModels.store(started.modelsDir(), started.cacheDir());
		try (PrintStream out = tee(console, runDir.resolve("kit.log"))) {
			out.println("Resuming " + runDir.getFileName() + ": " + cp.remaining().size() + " of " + selected.size()
					+ " probes left.");
			return execute(runDir, selected, cp, host, store, scale(runDir), out, console, style, privacy, root,
					readSkipped(runDir));
		}
	}

	private static int pack(KitOptions o, Path root, PrintStream console, KitBootstrap.Privacy privacy,
			ConsoleStyle style) throws IOException {
		Path runDir = o.runDir();
		return finish(runDir, Checkpoint.load(runDir), Json.read(runDir.resolve("host.json"), HostInfo.class), console,
				style, privacy, root, readSkipped(runDir));
	}

	// ── shared ───────────────────────────────────────────────────────────────

	private static int execute(Path runDir, List<Probe> selected, Checkpoint cp, HostInfo host, ModelStore store,
			double scale, PrintStream out, PrintStream console, ConsoleStyle style, KitBootstrap.Privacy privacy,
			Path root, List<Selection.Skip> skipped) throws Exception {
		try (KeepAwake awake = KeepAwake.start(out)) {
			Map<String, Path> modelPaths = new LinkedHashMap<>();
			Set<String> needed = new LinkedHashSet<>();
			for (Probe p : selected)
				if (cp.remaining().contains(p.id()))
					needed.addAll(p.models());
			if (!needed.isEmpty())
				out.println("Checking and downloading models. You may use the computer meanwhile.");
			for (String id : needed) {
				try {
					modelPaths.put(id, store.ensure(KitModels.byId(id), out));
				} catch (IOException e) {
					out.println("  " + id + ": " + e.getMessage());
					for (Probe p : selected)
						if (p.models().contains(id) && cp.remaining().contains(p.id()))
							cp = cp.with(new ProbeOutcome(p.id(), ProbeOutcome.ERROR, 0, 0,
									"model " + id + ": " + e.getMessage(), 0, 0, false));
					cp.save(runDir);
				}
			}
			out.println();
			List<String> remaining = cp.remaining();
			List<Probe> toRun = selected.stream().filter(p -> remaining.contains(p.id())).toList();
			cp = new RunSession(runDir, selected, cp, new ProbeRunner(modelPaths),
					new Progress(out, console, style, toRun, scale, runDir.resolve(RunSession.PROBES_DIR))).run();
		}
		return finish(runDir, cp, host, out, style, privacy, root, skipped);
	}

	private static int finish(Path runDir, Checkpoint cp, HostInfo host, PrintStream out, ConsoleStyle style,
			KitBootstrap.Privacy privacy, Path root, List<Selection.Skip> skipped) throws IOException {
		String[] commit = KitBootstrap.junoCommit(KitBootstrap.junoRoot(root));
		@SuppressWarnings("unchecked")
		Map<String, Object> hostMap = Json.MAPPER.convertValue(host, Map.class);
		Manifest m = new Manifest(Manifest.SCHEMA_VERSION, "run", KitBootstrap.kitVersion(root), commit[0],
				Boolean.parseBoolean(commit[1]), kitJarSha256(), cp.suite(), cp.selected(), cp.startedUtc(), nowUtc(),
				hostMap);
		m.write(runDir.resolve(Manifest.FILE));
		String buildLog = System.getProperty("juno.kit.buildLog");
		if (buildLog != null && Files.isRegularFile(Path.of(buildLog)) && !Files.exists(runDir.resolve("build.log")))
			Files.copy(Path.of(buildLog), runDir.resolve("build.log"));
		RunSummary summary = ReportWriter.write(runDir, m, host, cp, skipped);
		String label = KitBootstrap.hostLabel(host.os(), host.arch(), host.cpuModel(),
				host.gpus().isEmpty() ? null : host.gpus().get(0).name());
		Path zip = runDir.toAbsolutePath().getParent().resolve(KitBootstrap.zipName(cp.startedUtc(), label));
		ResultsPacker.pack(runDir, zip, privacy);
		printEnd(out, summary, runDir, zip, style);
		recordTested(runDir, root, out);
		return 0;
	}

	/**
	 * Adds the models the run in {@code runDir} passed to the kit checkout's {@code assets/complete-models.json}; a
	 * kit started outside a checkout (no {@code assets/}) records nothing.
	 */
	private static void recordTested(Path runDir, Path root, PrintStream out) throws IOException {
		if (!Files.isDirectory(root.resolve("assets")))
			return;
		List<String> recorded = CompleteModels.record(runDir, CompleteModels.file(root));
		if (!recorded.isEmpty())
			out.println("Tested models recorded in assets/" + CompleteModels.FILE + ": " + String.join(", ", recorded));
	}

	/** The verdict, what needs attention, and where the report and the zip are; the details are in the report. */
	static void printEnd(PrintStream out, RunSummary s, Path runDir, Path zip, ConsoleStyle style) {
		RunSummary.Counts c = s.counts();
		boolean bad = c.failed() > 0 || c.errors() > 0;
		out.println();
		out.println(style.bold("Finished.") + " " + (bad ? style.bad(s.verdict()) : s.verdict()));
		if (!s.attention().isEmpty()) {
			out.println(style.warn("Needs attention:"));
			for (String a : s.attention()) {
				StringBuilder b = new StringBuilder();
				SummaryText.wrap(b, a, "  - ", "    ");
				out.print(b);
			}
		}
		out.println("  " + style.dim("Report ") + "  " + runDir.resolve(ReportWriter.REPORT).toAbsolutePath());
		out.println("  " + style.dim("Summary") + "  " + runDir.resolve(ReportWriter.SUMMARY).toAbsolutePath());
		out.println("  " + style.dim("Send   ") + "  " + style.bold(zip.toString()));
		out.println("Nothing was uploaded. Read the report first if you want to see what you are sending.");
	}

	private static double scale(Path runDir) throws IOException {
		Path f = runDir.resolve(RunSession.PROBES_DIR).resolve("calibration.json");
		if (!Files.isRegularFile(f))
			return 1.0;
		for (ProbeReport.Reading r : Json.read(f, ProbeReport.class).readings())
			if (r.name().equals(CalibrationProbe.READING) && !r.values().isEmpty())
				return Estimator.scale(r.median(), ProbeCatalog.REFERENCE_CALIBRATION_MS);
		return 1.0;
	}

	private static long downloadBytes(List<Probe> probes, Map<String, Path> present) {
		Set<String> ids = new LinkedHashSet<>();
		for (Probe p : probes)
			for (String id : p.models())
				if (!present.containsKey(id))
					ids.add(id);
		long b = 0;
		for (String id : ids)
			b += KitModels.byId(id).bytes();
		return b;
	}

	/** Bytes per second over the first 8 MiB of the first model to download; 0 when it cannot be measured. */
	private static double measureRate(List<Probe> probes, Map<String, Path> present) {
		for (Probe p : probes)
			for (String id : p.models()) {
				if (present.containsKey(id))
					continue;
				SupportedModel m = KitModels.byId(id);
				try {
					HttpClient http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL)
							.connectTimeout(Duration.ofSeconds(10)).build();
					long t0 = System.nanoTime();
					HttpResponse<byte[]> r = http.send(HttpRequest
							.newBuilder(URI.create(KitModels.CATALOG.checkout(m)))
							.header("Range", "bytes=0-8388607").timeout(Duration.ofSeconds(60)).build(),
							HttpResponse.BodyHandlers.ofByteArray());
					double s = (System.nanoTime() - t0) / 1e9;
					return s > 0 ? r.body().length / s : 0;
				} catch (IOException e) {
					return 0;
				} catch (InterruptedException e) {
					Thread.currentThread().interrupt();
					return 0;
				}
			}
		return 0;
	}

	private static boolean reachable(String url) {
		try {
			HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();
			int code = http.send(HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(10))
					.method("HEAD", HttpRequest.BodyPublishers.noBody()).build(), HttpResponse.BodyHandlers.discarding())
					.statusCode();
			return code > 0 && code < 500;
		} catch (IOException e) {
			return false;
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			return false;
		}
	}

	private static String kitJarSha256() {
		try {
			Path p = Path.of(KitMain.class.getProtectionDomain().getCodeSource().getLocation().toURI());
			return Files.isRegularFile(p) ? ModelStore.sha256(p) : "not-a-jar";
		} catch (Exception e) {
			return "unknown";
		}
	}

	static String nowUtc() {
		return ZonedDateTime.now(ZoneOffset.UTC).format(KitBootstrap.UTC_STAMP);
	}

	private static Path existingAncestor(Path p) {
		Path c = p.toAbsolutePath();
		while (c != null && !Files.exists(c))
			c = c.getParent();
		return c != null ? c : Path.of(".").toAbsolutePath();
	}

	private static List<Map<String, String>> skipsToMaps(List<Selection.Skip> skips) {
		List<Map<String, String>> out = new ArrayList<>();
		for (Selection.Skip s : skips)
			out.add(Map.of("id", s.probe().id(), "reason", s.reason()));
		return out;
	}

	private static List<Selection.Skip> readSkipped(Path runDir) throws IOException {
		Path f = runDir.resolve("skipped.json");
		if (!Files.isRegularFile(f))
			return List.of();
		List<Selection.Skip> out = new ArrayList<>();
		for (Map<String, String> m : Json.MAPPER.readValue(f.toFile(), new TypeReference<List<Map<String, String>>>() {
		}))
			out.add(new Selection.Skip(ProbeCatalog.byId(m.get("id")), m.get("reason")));
		return out;
	}

	// ── console ──────────────────────────────────────────────────────────────

	private static void printHost(PrintStream out, HostInfo h, ConsoleStyle style) {
		out.printf(Locale.ROOT, "  %s  %s, %d cores, %d threads, %d-bit vectors%n", style.dim("CPU  "), h.cpuModel(),
				h.cores(), h.threads(), h.intVectorBits());
		out.printf(Locale.ROOT, "  %s  %.1f GiB%n", style.dim("RAM  "), h.ramBytes() / (double) (1L << 30));
		if (h.gpus().isEmpty())
			out.printf(Locale.ROOT, "  %s  %s%n", style.dim("GPU  "), h.cuda() || h.rocm() ? "detected by Juno"
					: "none Juno can use");
		for (HostInfo.Gpu g : h.gpus()) {
			boolean usable = "AMD".equalsIgnoreCase(g.vendor()) ? h.rocm() : h.cuda();
			out.printf(Locale.ROOT, "  %s  %s, %d MiB, %s%n", style.dim("GPU  "), g.displayName(), g.memoryBytes() >> 20,
					usable ? style.good("AMD".equalsIgnoreCase(g.vendor()) ? "ROCm ready" : "CUDA ready")
							: style.warn("Juno cannot use it"));
			if (!usable && h.backend().get("cudaUnavailableReason") instanceof String why
					&& !"AMD".equalsIgnoreCase(g.vendor()))
				out.println("         " + style.dim(why));
		}
		out.printf(Locale.ROOT, "  %s  %s %s, %s%n", style.dim("OS   "), h.os(), h.osVersion(),
				KitBootstrap.archName(h.arch()));
		if (h.power().hasBattery()) {
			String p = (h.power().onBattery() ? "on battery" : "on mains")
					+ (h.power().percent() >= 0 ? ", " + h.power().percent() + "%" : "");
			out.printf(Locale.ROOT, "  %s  %s%n", style.dim("Power"), h.power().onBattery() ? style.warn(p) : p);
		}
	}

	/** One line per reason a probe cannot run here, with how many it holds back. */
	private static void printSkipGroups(PrintStream out, List<Selection.Skip> skipped, ConsoleStyle style) {
		Map<String, Integer> byReason = new LinkedHashMap<>();
		for (Selection.Skip s : skipped)
			byReason.merge(s.reason(), 1, Integer::sum);
		byReason.forEach((reason, n) -> out.println("  " + style.warn(n + " not run:") + " " + reason));
		if (!byReason.isEmpty())
			out.println("  " + style.dim("--plan lists every probe and why"));
	}

	private static void printList(PrintStream out, List<Probe> catalog, HostInfo host, Set<String> available,
			Map<String, Path> present) {
		out.println("Probes:");
		for (Probe p : catalog) {
			String why = p.requirements().unmetBy(host);
			for (String m : p.models())
				if (why == null && !available.contains(m))
					why = "model " + m + " is neither present nor downloadable";
			out.printf(Locale.ROOT, "  %-30s %-7s %-17s %s%n", p.id(), p.kind(), String.join(",", p.suites()),
					why == null ? "runnable" : "not runnable: " + why);
		}
		out.println("Models:");
		for (SupportedModel m : KitModels.all())
			out.printf(Locale.ROOT, "  %-15s %6d MiB  %-3s %s%s%n", m.id(), m.bytes() >> 20, m.repository(),
					present.containsKey(m.id()) ? "present: " + present.get(m.id())
							: "downloads from " + KitModels.CATALOG.checkout(m),
					m.id().equals(KitModels.defaultModel().id()) ? "  (default)" : "");
	}

	private static void printPlan(PrintStream out, String suite, Selection.Result plan, Map<String, Path> present,
			KitOptions o) throws IOException {
		out.println("Plan for suite " + suite + " (nothing is written, downloaded or built):");
		for (Probe p : plan.selected())
			out.printf(Locale.ROOT, "  %-30s about %s on the reference host%n", p.id(),
					Progress.minutes(p.refCostSeconds()));
		printSkipped(out, plan.skipped());
		long bytes = downloadBytes(plan.selected(), present);
		Set<String> models = new LinkedHashSet<>();
		for (Probe p : plan.selected())
			models.addAll(p.models());
		for (String id : models)
			out.printf(Locale.ROOT, "  model %-15s %s%n", id, present.containsKey(id) ? "present: " + present.get(id)
					: "download " + (KitModels.byId(id).bytes() >> 20) + " MiB");
		out.printf(Locale.ROOT, "Downloads: %d MiB into %s (%d MiB free).%n", bytes >> 20, o.cacheDir(),
				Files.getFileStore(existingAncestor(o.cacheDir())).getUsableSpace() >> 20);
		Estimator.Range r = Estimator.estimate(plan.selected(), 1.0, 0, 0);
		out.printf(Locale.ROOT, "Time: %s to %s at the reference host's speed, plus downloads; a run calibrates"
				+ " this to the machine before it asks to start.%n", Progress.minutes(r.low().toSeconds()),
				Progress.minutes(r.high().toSeconds()));
	}

	private static void printSkipped(PrintStream out, List<Selection.Skip> skipped) {
		if (skipped.isEmpty())
			return;
		out.println("Not run on this machine:");
		for (Selection.Skip s : skipped)
			out.printf(Locale.ROOT, "  %-30s %s%n", s.probe().id(), s.reason());
	}

	static void warnings(PrintStream out, HostInfo host, List<Probe> probes, long downloadBytes, ConsoleStyle style) {
		if (host.power().onBattery())
			out.println("  " + style.warn("On battery" + (host.power().percent() >= 0
					? " (" + host.power().percent() + "%)" : "") + ".")
					+ " Plug it in: readings on battery are slower and noisier, and a long run can drain it.");
		if (downloadBytes > 0)
			out.printf(Locale.ROOT, "  Downloads: %d MiB%s. You may use the computer while they run.%n",
					downloadBytes >> 20, "yes".equals(host.metered()) ? " over a METERED connection" : "");
		if (probes.stream().anyMatch(p -> p.requirements().cuda() || p.requirements().rocm()))
			out.println("  Close games, 3D and video programs before the GPU probes: other GPU work changes GPU"
					+ " readings.");
		out.println("  During measurements leave the computer idle: other programs' CPU use is sampled, and a"
				+ " reading taken under load is re-run.");
	}

	private static String menu(PrintStream out, BufferedReader in, List<Probe> catalog, HostInfo host,
			Set<String> available) throws IOException {
		out.println("What should the kit run? (times are at the reference host's speed, before calibration)");
		List<String> suites = List.of("quick", "cpu", "gpu", "all", "custom");
		for (int i = 0; i < suites.size(); i++) {
			String s = suites.get(i);
			if (s.equals("custom")) {
				out.printf(Locale.ROOT, "  %d) custom  choose probes by id%n", i + 1);
				continue;
			}
			Selection.Result r = Selection.select(catalog, s, List.of(), host, available, null, 1.0);
			Estimator.Range e = Estimator.estimate(r.selected(), 1.0, 0, 0);
			out.printf(Locale.ROOT, "  %d) %-7s %d probes runnable, %d not, about %s to %s%n", i + 1, s,
					r.selected().size(), r.skipped().size(), Progress.minutes(e.low().toSeconds()),
					Progress.minutes(e.high().toSeconds()));
		}
		out.print("Choose 1 to 5 [1]: ");
		out.flush();
		String line = in.readLine();
		if (line == null || line.isBlank())
			return "quick";
		try {
			int n = Integer.parseInt(line.trim());
			if (n >= 1 && n <= suites.size())
				return suites.get(n - 1);
		} catch (NumberFormatException ignored) {
		}
		if (suites.contains(line.trim()))
			return line.trim();
		throw new IllegalArgumentException("no such choice: " + line.trim());
	}

	private static List<String> askProbes(PrintStream out, BufferedReader in, List<Probe> catalog) throws IOException {
		for (Probe p : catalog)
			out.printf(Locale.ROOT, "  %-30s %s%n", p.id(), p.title());
		out.print("Probe ids, comma-separated: ");
		out.flush();
		String line = in.readLine();
		List<String> ids = new ArrayList<>();
		if (line != null)
			for (String s : line.split(","))
				if (!s.isBlank())
					ids.add(s.trim());
		return ids;
	}

	private static boolean confirm(PrintStream out, BufferedReader in) throws IOException {
		out.print("Start? [Y/n] ");
		out.flush();
		String line = in.readLine();
		return line == null || line.isBlank() || line.trim().toLowerCase(Locale.ROOT).startsWith("y");
	}

	/**
	 * Console output also written to the run's {@code kit.log}, without colors or cursor moves ({@link
	 * PlainLogStream}); closing it leaves the console open.
	 */
	private static PrintStream tee(PrintStream console, Path log) throws IOException {
		OutputStream file = new PlainLogStream(
				Files.newOutputStream(log, StandardOpenOption.CREATE, StandardOpenOption.APPEND));
		return new PrintStream(new OutputStream() {
			@Override
			public void write(int b) throws IOException {
				console.write(b);
				file.write(b);
			}

			@Override
			public void write(byte[] b, int off, int len) throws IOException {
				console.write(b, off, len);
				file.write(b, off, len);
			}

			@Override
			public void flush() throws IOException {
				console.flush();
				file.flush();
			}

			@Override
			public void close() throws IOException {
				console.flush();
				file.close();
			}
		}, true, StandardCharsets.UTF_8);
	}
}
