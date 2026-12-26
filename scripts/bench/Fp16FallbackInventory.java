import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import javax.tools.ToolProvider;

import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;

/**
 * Which weight matrices of a GGUF file Juno keeps packed on a CUDA device and which it expands to FP16, what each
 * costs there, and how far five ways of counting the upload are from the memory it takes.
 *
 * <p>Every reading is a JVM of its own: it loads the whole model through the handler Juno serves it with
 * ({@code --gpu-layers auto}), reads the handler's device matrices, then prefills {@code --n-prompt} tokens in the
 * chunk {@code juno local} would use. The memory an upload holds, and the most the prefill reaches, are the driver's figure
 * for this process (NVML), not the card's free memory: on a card that also drives a desktop the free memory moved by over
 * 100 MiB during one load. Free memory before, after and at its lowest is recorded for reading only. Readings run one after the
 * other, since they share the card. Five counts of the upload are set against the memory it holds:
 * <ul>
 * <li>{@code file}: the uploaded matrices at their size in the file;</li>
 * <li>{@code rule}: what the {@code auto} stop rule assumed, layer by layer: the dearest layer so far, so nothing for
 * the first layer, and nothing for an output projection packed or expanded by the LLaMA-family handler. Builds that log
 * a budget judge by that instead;</li>
 * <li>{@code layout}: the matrices at their size on the device, 2 bytes a weight when expanded;</li>
 * <li>{@code pages}: the same with each matrix over 1 MiB rounded up to the driver's 2 MiB pages (smaller ones share
 * pages). The stop rule reads free memory, so {@code rule} is counted in pages too;</li>
 * <li>{@code budget}: the figure the handler logs before it uploads anything ("weight upload budget N MiB"), 0 for a
 * build that logs none.</li>
 * </ul>
 *
 * <p>Run as a single-file source program with Juno's shaded player jar on the class path:
 *
 * <pre>
 * java -cp juno-player-X-shaded.jar Fp16FallbackInventory.java --out DIR [--reps 3] [--n-prompt 512] [--heap 12g] [--mmq auto|off] a.gguf ...
 * java -cp juno-player-X-shaded.jar Fp16FallbackInventory.java --selftest
 * </pre>
 *
 * Writes {@code DIR/results.tsv} (one line per reading), {@code DIR/tensors.tsv} (one line per file, tensor role,
 * format and residency), {@code DIR/summary.md} (medians) and {@code DIR/run-<rep>-<file>.log}. Exit: 0 when every
 * reading ran and the repetitions placed the same matrices, 1 otherwise, 2 on a usage error.
 */
public final class Fp16FallbackInventory {

	private static final String RESULT = "INVENTORY\t";
	private static final String TENSORS = "TENSORS\t";
	private static final double MIB = 1024.0 * 1024.0;
	private static final long PAGE = 2L << 20;
	private static final Pattern BUDGET = Pattern.compile("weight upload budget (\\d+) MiB");

	/** Handler field to GGUF tensor, by the field's name without its {@code Q4Dev} / {@code Dev} suffix. */
	private static final Map<String, String[]> ROLES = Map.ofEntries(
			Map.entry("wq", new String[] { "attn_q" }), Map.entry("wk", new String[] { "attn_k" }),
			Map.entry("wv", new String[] { "attn_v" }), Map.entry("wo", new String[] { "attn_output" }),
			Map.entry("wGate", new String[] { "ffn_gate" }), Map.entry("wUp", new String[] { "ffn_up" }),
			Map.entry("wDown", new String[] { "ffn_down" }), Map.entry("attnQ", new String[] { "attn_q", "attn_qkv" }),
			Map.entry("attnK", new String[] { "attn_k", "attn_qkv" }),
			Map.entry("attnV", new String[] { "attn_v", "attn_qkv" }), Map.entry("attnQkv", new String[] { "attn_qkv" }),
			Map.entry("ffnGate", new String[] { "ffn_gate", "ffn_up" }), Map.entry("ffnUp", new String[] { "ffn_up" }),
			Map.entry("ffnGateUp", new String[] { "ffn_up" }), Map.entry("outputProj", new String[] { "output" }));

	/** One device matrix: {@code layer} is -1 for the output projection. */
	record Matrix(int layer, String tensor, String format, int rows, int cols, boolean packed, String why, long fileBytes,
			long deviceBytes) {
		long weights() {
			return (long) rows * cols;
		}
	}

	private Fp16FallbackInventory() {
	}

	public static void main(String[] args) throws Exception {
		if (args.length == 2 && args[0].equals("--reading")) {
			reading(Path.of(args[1]), Integer.getInteger("inventory.nPrompt"));
			// The device context's threads are not daemons everywhere; the reading is printed.
			System.exit(0);
		}
		if (args.length == 1 && args[0].equals("--selftest")) {
			selftest();
			return;
		}
		Path out = null;
		int reps = 3, nPrompt = 512;
		String heap = "12g", mmq = "auto";
		List<Path> files = new ArrayList<>();
		for (int i = 0; i < args.length; i++)
			switch (args[i]) {
			case "--out" -> out = Path.of(args[++i]);
			case "--reps" -> reps = Integer.parseInt(args[++i]);
			case "--n-prompt" -> nPrompt = Integer.parseInt(args[++i]);
			case "--heap" -> heap = args[++i];
			case "--mmq" -> mmq = args[++i];
			default -> files.add(Path.of(args[i]));
			}
		if (out == null || files.isEmpty() || reps < 1 || files.stream().anyMatch(f -> !Files.isRegularFile(f))) {
			System.err.println("usage: --out DIR [--reps 3] [--n-prompt 512] [--heap 12g] [--mmq auto|off] FILE.gguf ... (files must exist)");
			System.exit(2);
		}
		System.exit(drive(out, reps, nPrompt, heap, mmq, files) ? 0 : 1);
	}

	// ── the driver ─────────────────────────────────────────────────────────────

	private static boolean drive(Path out, int reps, int nPrompt, String heap, String mmq, List<Path> files)
			throws Exception {
		Files.createDirectories(out);
		Path classes = Files.createTempDirectory("fp16-inventory");
		String source = System.getProperty("jdk.launcher.sourcefile");
		String jar = System.getProperty("java.class.path");
		if (ToolProvider.getSystemJavaCompiler().run(null, null, null, "-cp", jar, "-d", classes.toString(), source) != 0)
			throw new IOException("could not compile " + source);

		Map<String, List<Map<String, String>>> readings = new TreeMap<>();
		Map<String, List<String>> tensors = new TreeMap<>();
		boolean ok = true;
		for (int rep = 1; rep <= reps; rep++)
			for (Path file : files) {
				String name = file.getFileName().toString();
				Process p = new ProcessBuilder(Path.of(System.getProperty("java.home"), "bin", "java").toString(),
						"--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED", "-Xmx" + heap,
						"-DJUNO_GPU_LAYERS=auto", "-DJUNO_MMQ=" + mmq, "-Dinventory.nPrompt=" + nPrompt, "-cp",
						classes + System.getProperty("path.separator") + jar, "Fp16FallbackInventory", "--reading",
						file.toString()).redirectErrorStream(true).start();
				p.getOutputStream().close();
				String log = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8)
						.replace(file.toAbsolutePath().getParent().toString(), "<models>")
						.replace(System.getProperty("user.home"), "~");
				int rc = p.waitFor();
				Files.writeString(out.resolve("run-" + rep + "-" + name + ".log"), log);
				List<String> rows = log.lines().filter(l -> l.startsWith(TENSORS))
						.map(l -> name + "\t" + l.substring(TENSORS.length())).toList();
				String result = log.lines().filter(l -> l.startsWith(RESULT)).findFirst().orElse(null);
				if (rc != 0 || result == null) {
					System.err.println("rep " + rep + " " + name + ": FAILED (exit " + rc + "), see its log");
					ok = false;
					continue;
				}
				List<String> first = tensors.putIfAbsent(name, rows);
				if (first != null && !first.equals(rows)) {
					System.err.println("rep " + rep + " " + name + ": placed other matrices than the first repetition");
					ok = false;
				}
				Map<String, String> r = parse(result.substring(RESULT.length()));
				readings.computeIfAbsent(name, k -> new ArrayList<>()).add(r);
				System.err.println("rep " + rep + " " + name + ": held " + mib(r, "heldBytes") + " MiB, peak "
						+ mib(r, "peakBytes") + " MiB, fallbacks " + r.get("oomFallbacks"));
			}
		write(out, readings, tensors);
		return ok;
	}

	private static void write(Path out, Map<String, List<Map<String, String>>> readings, Map<String, List<String>> tensors)
			throws IOException {
		StringBuilder tsv = new StringBuilder(), md = new StringBuilder();
		StringBuilder roles = new StringBuilder(
				"file\ttensor\tformat\tresidency\twhy\tmatrices\tweights\tfileBytes\tdeviceBytes\n");
		md.append("| File | Layers on GPU | Weights packed / FP16 | File B/weight | Device B/weight | Held MiB (min to max) | Held at the prefill's peak MiB |"
				+ " file / held | rule / held | layout / held | pages / held | budget / held | Notices | Free MiB before, after, lowest in prefill | Chunk |"
				+ " Dequants host / device | Out-of-memory fallbacks |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
		for (var e : readings.entrySet()) {
			List<Map<String, String>> r = e.getValue();
			if (tsv.isEmpty())
				tsv.append("file\trep\t").append(String.join("\t", r.get(0).keySet())).append('\n');
			for (int i = 0; i < r.size(); i++)
				tsv.append(e.getKey()).append('\t').append(i + 1).append('\t').append(String.join("\t", r.get(i).values()))
						.append('\n');
			for (String row : tensors.get(e.getKey()))
				roles.append(row).append('\n');
			Map<String, String> one = r.get(0);
			double held = median(r, "heldBytes"), weights = median(r, "packedWeights") + median(r, "fp16Weights");
			double[] sorted = r.stream().mapToDouble(m -> Double.parseDouble(m.get("heldBytes"))).sorted().toArray();
			md.append(String.format(Locale.ROOT,
					"| %s | %s/%s%s | %.0f%% / %.0f%% | %.4f | %.4f | %.0f (%.0f to %.0f) | %.0f | %.3f | %.3f | %.3f | %.3f | %.3f | %.0f | %.0f, %.0f,"
							+ " %.0f | %s | %.0f / %.0f | %.0f |%n",
					e.getKey(), one.get("deviceLayers"), one.get("layers"), one.get("output"),
					100 * median(r, "packedWeights") / weights, 100 * median(r, "fp16Weights") / weights,
					median(r, "fileBytes") / weights, median(r, "layoutBytes") / weights, held / MIB, sorted[0] / MIB,
					sorted[sorted.length - 1] / MIB, median(r, "peakBytes") / MIB, median(r, "fileBytes") / held, median(r, "ruleBytes") / held,
					median(r, "layoutBytes") / held, median(r, "pageBytes") / held,
					median(r, "budgetBytes") / held, median(r, "notices"), median(r, "freeBefore") / MIB, median(r, "freeAfter") / MIB,
					median(r, "freeLowest") / MIB, one.get("chunk"), median(r, "hostDequants"),
					median(r, "deviceDequants"), median(r, "oomFallbacks")));
		}
		Files.writeString(out.resolve("results.tsv"), tsv, StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
		Files.writeString(out.resolve("tensors.tsv"), roles);
		Files.writeString(out.resolve("summary.md"), md);
		System.out.print(md);
	}

	private static Map<String, String> parse(String line) {
		Map<String, String> m = new TreeMap<>();
		for (String kv : line.split("\t"))
			m.put(kv.substring(0, kv.indexOf('=')), kv.substring(kv.indexOf('=') + 1));
		return m;
	}

	private static String mib(Map<String, String> r, String key) {
		return String.format(Locale.ROOT, "%.0f", Long.parseLong(r.get(key)) / MIB);
	}

	private static double median(List<Map<String, String>> r, String key) {
		return median(r.stream().mapToDouble(m -> Double.parseDouble(m.get(key))).toArray());
	}

	static double median(double[] v) {
		double[] s = v.clone();
		Arrays.sort(s);
		int n = s.length;
		return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
	}

	/** What the stop rule assumed for layers that took {@code layerBytes}: each at the dearest one before it. */
	static long ruleBytes(long[] layerBytes) {
		long sum = 0, dearest = 0;
		for (long b : layerBytes) {
			sum += dearest;
			dearest = Math.max(dearest, b);
		}
		return sum;
	}

	/** Device memory an allocation of {@code bytes} takes: whole pages over 1 MiB, its own size up to that (shared pages). */
	static long pageBytes(long bytes) {
		return bytes <= PAGE / 2 ? bytes : (bytes + PAGE - 1) / PAGE * PAGE;
	}

		/** The bytes of a "weight upload budget N MiB" log line, 0 for any other. */
		static long budgetBytes(String message) {
			Matcher m = BUDGET.matcher(message);
			return m.find() ? Long.parseLong(m.group(1)) << 20 : 0;
		}

		private static void selftest() {
			check(budgetBytes("Llama: weight upload budget 2076 MiB for 16 of 16 layers and the output projection") == 2076L << 20,
					"the logged budget");
			check(budgetBytes("GPU weight upload complete") == 0, "a line without a budget");
		check(median(new double[] { 3, 1, 2 }) == 2, "median of three");
		check(median(new double[] { 4, 1 }) == 2.5, "median of two");
		check(ruleBytes(new long[] { 10, 10, 10 }) == 20, "the first layer is not counted");
		check(ruleBytes(new long[] { 5, 9, 7, 7 }) == 5 + 9 + 9, "each layer at the dearest before it");
		check(ruleBytes(new long[] {}) == 0, "no layers");
		check(pageBytes(PAGE) == PAGE && pageBytes(PAGE + 1) == 2 * PAGE, "whole pages");
		check(pageBytes(PAGE / 2) == PAGE / 2, "a small matrix shares its page");
		System.out.println("selftest ok");
	}

	private static void check(boolean ok, String what) {
		if (!ok)
			throw new AssertionError(what);
	}

	// ── one reading, in its own JVM ────────────────────────────────────────────

	private static void reading(Path file, int nPrompt) throws Exception {
		AtomicInteger fallbacks = new AtomicInteger(), notices = new AtomicInteger();
		AtomicLong budget = new AtomicLong();
		Logger logger = Logger.getLogger("cab.ml.juno");
		logger.addHandler(new Handler() {
			@Override
			public void publish(LogRecord r) {
				String m = String.valueOf(r.getMessage());
				if (r.getLevel().intValue() >= Level.WARNING.intValue()
						&& (m.contains("OOM") || m.contains("out of device memory") || m.contains("insufficient GPU VRAM")))
					fallbacks.incrementAndGet();
				if (m.contains("weights expanded to"))
					notices.incrementAndGet();
				budget.accumulateAndGet(budgetBytes(m), Math::max);
			}

			@Override
			public void flush() {
			}

			@Override
			public void close() {
			}
		});

		cab.ml.juno.node.GpuContext gpu = cab.ml.juno.node.GpuContext.init(0);
		cab.ml.juno.node.CudaMatVec backend = new cab.ml.juno.node.CudaMatVec(gpu);
		cab.ml.juno.node.LlamaConfig cfg;
		try (var r = cab.ml.juno.node.GgufReader.open(file)) {
			cfg = cab.ml.juno.node.LlamaConfig.from(r);
		}
		int layers = cfg.numLayers();
		var shard = new cab.ml.juno.node.ShardContext("inventory", 0, layers, true, true, cfg.vocabSize(), cfg.hiddenDim(),
				cfg.numHeads());

		Path jfr = Files.createTempFile("fp16-inventory", ".jfr");
		long before, after, ownBefore, ownAfter;
		long[] extremes;
		int chunk;
		List<Matrix> matrices;
		String handlerName;
		try (Recording recording = new Recording()) {
			recording.enable("juno.WeightDequant").with("period", "endChunk");
			recording.start();
			before = gpu.freeVramBytes();
			ownBefore = OwnMemory.bytes();
			var handler = cab.ml.juno.node.ForwardPassHandlerLoader.load(file, shard, backend);
			after = gpu.freeVramBytes();
			ownAfter = OwnMemory.bytes();
			handlerName = handler.getClass().getSimpleName();
			matrices = matrices(handler, file);
			chunk = cab.ml.juno.coordinator.PrefillChunkDefaults.resolve(
					cab.ml.juno.coordinator.PrefillChunkDefaults.Surface.LOCAL_REPL, null, true, gpu, List.of(handler));
			extremes = prefill(handler, shard, gpu, nPrompt, chunk, cfg.vocabSize());
			recording.stop();
			recording.dump(jfr);
		}
		Map<String, Long> dequants = dequants(jfr);
		Files.delete(jfr);

		long[] perLayer = new long[layers];
		boolean[] resident = new boolean[layers];
		long packedWeights = 0, fp16Weights = 0, fileBytes = 0, layoutBytes = 0, pageBytes = 0;
		String output = ", output on CPU";
		for (Matrix m : matrices) {
			if (m.layer() >= 0) {
				perLayer[m.layer()] += pageBytes(m.deviceBytes());
				resident[m.layer()] = true;
			} else {
				output = m.packed() ? " + output packed" : " + output FP16";
			}
			if (m.packed())
				packedWeights += m.weights();
			else
				fp16Weights += m.weights();
			fileBytes += m.fileBytes();
			layoutBytes += m.deviceBytes();
			pageBytes += pageBytes(m.deviceBytes());
		}
		int deviceLayers = 0;
		while (deviceLayers < layers && resident[deviceLayers])
			deviceLayers++;
		long rule = ruleBytes(Arrays.copyOf(perLayer, deviceLayers));
		// Phi-3 and Qwen3 ask the rule before their output projection, at its real size; the LLaMA family does not.
		if (!handlerName.startsWith("Llama"))
			rule += matrices.stream().filter(m -> m.layer() < 0).mapToLong(Matrix::deviceBytes).sum();

		for (String row : byRole(matrices))
			System.out.println(TENSORS + row);
		System.out.println(RESULT + String.join("\t", "handler=" + handlerName, "layers=" + layers,
				"deviceLayers=" + deviceLayers, "output=" + output, "packedWeights=" + packedWeights,
				"fp16Weights=" + fp16Weights, "fileBytes=" + fileBytes, "layoutBytes=" + layoutBytes, "pageBytes=" + pageBytes, "budgetBytes=" + budget.get(), "notices=" + notices.get(), "ruleBytes=" + rule,
				"heldBytes=" + (ownAfter - ownBefore), "peakBytes=" + (extremes[0] - ownBefore), "freeBefore=" + before,
				"freeAfter=" + after, "freeLowest=" + extremes[1], "chunk=" + chunk,
				"hostDequants=" + dequants.getOrDefault("host", 0L),
				"deviceDequants=" + dequants.getOrDefault("device", 0L), "oomFallbacks=" + fallbacks.get()));
	}

	/** Prefills {@code nPrompt} tokens in windows of {@code chunk}: the most this process held, the least left free. */
	private static long[] prefill(cab.ml.juno.node.ForwardPassHandler handler, cab.ml.juno.node.ShardContext shard,
			cab.ml.juno.node.GpuContext gpu, int nPrompt, int chunk, int vocab) throws InterruptedException {
		AtomicLong lowest = new AtomicLong(gpu.freeVramBytes());
		AtomicLong most = new AtomicLong(OwnMemory.bytes());
		AtomicBoolean done = new AtomicBoolean();
		Thread poller = new Thread(() -> {
			while (!done.get()) {
				lowest.accumulateAndGet(gpu.freeVramBytes(), Math::min);
				most.accumulateAndGet(OwnMemory.bytes(), Math::max);
				try {
					Thread.sleep(1);
				} catch (InterruptedException ex) {
					return;
				}
			}
		}, "free-memory-poller");
		poller.start();
		try {
			for (int start = 0; start < nPrompt; start += chunk) {
				int[] tokens = new int[Math.min(chunk, nPrompt - start)];
				for (int i = 0; i < tokens.length; i++)
					tokens[i] = 1000 + (int) (7919L * (start + i) % (vocab / 2));
				float[] logits = handler
						.forwardBatch(cab.ml.juno.node.BatchForwardRequest.withTokens("inventory", tokens, start), shard)
						.lastLogits();
				for (float f : logits)
					if (!Float.isFinite(f))
						throw new IllegalStateException("non-finite logit after position " + (start + tokens.length));
			}
		} finally {
			done.set(true);
			poller.join();
		}
		return new long[] { Math.max(most.get(), OwnMemory.bytes()), Math.min(lowest.get(), gpu.freeVramBytes()) };
	}

	/** Dequantizations by timing source: {@code host} at load, {@code device} inside a batched matmul. */
	private static Map<String, Long> dequants(Path jfr) throws IOException {
		Map<String, Long> counts = new TreeMap<>();
		for (RecordedEvent e : RecordingFile.readAllEvents(jfr))
			if (e.getEventType().getName().equals("juno.WeightDequant"))
				counts.merge(e.getString("timing"), e.getLong("count"), Long::sum);
		return counts;
	}

	/** Every weight matrix the handler holds on the device, read from its fields. */
	private static List<Matrix> matrices(Object handler, Path file) throws Exception {
		List<Matrix> found = new ArrayList<>();
		try (var gguf = cab.ml.juno.node.GgufReader.open(file)) {
			for (Field f : handler.getClass().getDeclaredFields()) {
				Class<?> t = f.getType().isArray() ? f.getType().getComponentType() : f.getType();
				if (!t.getName().startsWith("cab.ml.juno.node.Device") || !t.getName().endsWith("Matrix"))
					continue;
				f.setAccessible(true);
				Object value = f.get(handler);
				if (value == null)
					continue;
				int n = f.getType().isArray() ? Array.getLength(value) : 1;
				for (int li = 0; li < n; li++) {
					Object m = f.getType().isArray() ? Array.get(value, li) : value;
					if (m != null)
						found.add(matrix(m, f.getName(), f.getType().isArray() ? li : -1, gguf));
				}
			}
		}
		return found;
	}

	private static Matrix matrix(Object device, String field, int layer, cab.ml.juno.node.GgufReader gguf)
			throws ReflectiveOperationException {
		String[] tensors = ROLES.get(field.replaceAll("(Q4)?Dev$", ""));
		if (tensors == null)
			throw new IllegalStateException("unknown device matrix field " + field);
		String name = null, role = null;
		for (String tensor : tensors) {
			String candidate = layer < 0 ? "output.weight" : "blk." + layer + "." + tensor + ".weight";
			if (layer < 0 && !gguf.hasTensor(candidate))
				candidate = "token_embd.weight";
			if (gguf.hasTensor(candidate)) {
				name = candidate;
				role = layer < 0 ? (candidate.startsWith("token") ? "output (token_embd)" : "output") : tensor;
				break;
			}
		}
		if (name == null)
			throw new IllegalStateException("no tensor for device matrix " + field + "[" + layer + "]");
		int type = gguf.tensorType(name);
		if (device instanceof cab.ml.juno.node.DeviceQ4KMatrix q) {
			if (q.quantType() != type)
				throw new IllegalStateException(name + " is type " + type + ", its device matrix " + q.quantType());
			return new Matrix(layer, role, format(type), q.rows(), q.cols(), true, "packed kernel",
					fileBytes(type, q.rows(), q.cols()), q.byteLength());
		}
		var h = (cab.ml.juno.node.DeviceHalfMatrix) device;
		String why = !cab.ml.juno.node.DeviceQ4KMatrix.supportsType(type) ? "format has no packed kernel"
				: !cab.ml.juno.node.DeviceQ4KMatrix.supports(type, h.cols()) ? "row is not a multiple of 256 weights"
						: "the handler expands it whatever its format";
		return new Matrix(layer, role, format(type), h.rows(), h.cols(), false, why,
				fileBytes(type, h.rows(), h.cols()), 2L * h.rows() * h.cols());
	}

	private static long fileBytes(int type, int rows, int cols) {
		return cab.ml.juno.node.GgufReader.rawByteCount(type, (long) rows * cols);
	}

	private static String format(int type) throws ReflectiveOperationException {
		Method m = Class.forName("cab.ml.juno.node.WeightDequantEvent").getDeclaredMethod("format", int.class);
		m.setAccessible(true);
		try {
			return (String) m.invoke(null, type);
		} catch (InvocationTargetException e) {
			throw new IllegalStateException(e.getCause());
		}
	}

	private static List<String> byRole(List<Matrix> matrices) {
		Map<String, long[]> groups = new TreeMap<>();
		for (Matrix m : matrices) {
			long[] g = groups.computeIfAbsent(
					String.join("\t", m.tensor(), m.format(), m.packed() ? "packed" : "FP16", m.why()), k -> new long[4]);
			g[0]++;
			g[1] += m.weights();
			g[2] += m.fileBytes();
			g[3] += m.deviceBytes();
		}
		List<String> rows = new ArrayList<>();
		groups.forEach((k, g) -> rows.add(k + "\t" + g[0] + "\t" + g[1] + "\t" + g[2] + "\t" + g[3]));
		return rows;
	}

	/** The device memory the driver attributes to this process: {@code nvmlDeviceGetComputeRunningProcesses_v3}. */
	private static final class OwnMemory {

		private static final int MAX = 64;
		/** nvmlProcessInfo_t: int pid, padding, long usedGpuMemory, int gpuInstanceId, int computeInstanceId. */
		private static final long INFO_BYTES = 24;
		private static final MemorySegment DEVICE;
		private static final MethodHandle PROCESSES;

		static {
			SymbolLookup nvml = SymbolLookup.libraryLookup("libnvidia-ml.so.1", Arena.global());
			Linker linker = Linker.nativeLinker();
			try {
				check((int) linker.downcallHandle(nvml.find("nvmlInit_v2").orElseThrow(),
						FunctionDescriptor.of(ValueLayout.JAVA_INT)).invokeExact());
				MemorySegment slot = Arena.global().allocate(ValueLayout.ADDRESS);
				check((int) linker
						.downcallHandle(nvml.find("nvmlDeviceGetHandleByIndex_v2").orElseThrow(),
								FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS))
						.invokeExact(0, slot));
				DEVICE = slot.get(ValueLayout.ADDRESS, 0);
				PROCESSES = linker.downcallHandle(nvml.find("nvmlDeviceGetComputeRunningProcesses_v3").orElseThrow(),
						FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
								ValueLayout.ADDRESS));
			} catch (Throwable t) {
				throw new IllegalStateException("no NVML", t);
			}
		}

		static long bytes() {
			try (Arena arena = Arena.ofConfined()) {
				MemorySegment count = arena.allocate(ValueLayout.JAVA_INT);
				count.set(ValueLayout.JAVA_INT, 0, MAX);
				MemorySegment infos = arena.allocate(MAX * INFO_BYTES, 8);
				check((int) PROCESSES.invokeExact(DEVICE, count, infos));
				for (int i = 0; i < count.get(ValueLayout.JAVA_INT, 0); i++)
					if (infos.get(ValueLayout.JAVA_INT, i * INFO_BYTES) == ProcessHandle.current().pid())
						return infos.get(ValueLayout.JAVA_LONG, i * INFO_BYTES + 8);
				throw new IllegalStateException("this process is not on the device");
			} catch (RuntimeException e) {
				throw e;
			} catch (Throwable t) {
				throw new IllegalStateException(t);
			}
		}

		private static void check(int rc) {
			if (rc != 0)
				throw new IllegalStateException("NVML error " + rc);
		}
	}
}
