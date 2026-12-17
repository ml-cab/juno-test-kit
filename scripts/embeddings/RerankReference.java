import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reference token ids and relevance scores for the rerankers (maintainer tool). For every reranker below, runs
 * llama.cpp's llama-embedding with {@code --pooling rank} on the fixed pair corpus {@code fixtures/rerank/pairs.tsv}
 * (pair id, query, document) plus one long pair, and writes per model into {@code fixtures/rerank/reference/}:
 * {@code <model-id>.pairs.tsv} (the corpus plus this model's long pair), {@code <model-id>.ids.tsv} (token ids
 * exactly as the engine fed them), {@code <model-id>.scores.tsv} (raw scores, one per classifier output), and
 * {@code README.tsv} (reference build, time).
 *
 * <p>The long pair (id {@code long}) is the query "How does Juno serve embeddings?" with a document cut from
 * {@code fixtures/embeddings/corpus-long-2048.txt} (read twice over) so the whole pair fills min(context,
 * {@link #LONG_CAP}) tokens exactly. Pair form: the engine's own (bos query eos [sep] document eos, or the file's
 * rerank chat template); {@link #ADD_SEP} adds the original tokenizer's form where a file's metadata leaves it out
 * (XLM-RoBERTa pairs are {@code <s> q </s></s> d </s>}).
 *
 * <pre>
 * java scripts/embeddings/RerankReference.java [--juno-copy] [model-id ...]
 * </pre>
 *
 * {@code --juno-copy} also copies pairs and ids into {@code $JUNO_ROOT/tokenizer/src/test/resources/rerank/} and ids
 * and scores into {@code $JUNO_ROOT/node/src/test/resources/rerank/}. Environment: {@code LLAMA_CPP_BIN} (default
 * {@code ../llama.cpp/llama.cpp/build/bin} beside the workspace), {@code JUNO_MODELS_DIR}, {@code JUNO_ROOT}.
 */
public final class RerankReference {

	static final String LONG_QUERY = "How does Juno serve embeddings?";
	static final int LONG_CAP = 2048;
	static final List<String> ADD_SEP = List.of("--override-kv", "tokenizer.ggml.add_sep_token=bool:true");

	/** File, context length, extra engine args, classifier outputs; checked on the files 2026-12-12. */
	record Spec(String file, int context, List<String> extra, int outputs) {
	}

	static final Map<String, Spec> MODELS = new LinkedHashMap<>();
	static {
		MODELS.put("bge-reranker-base", new Spec("bge-reranker-base-Q8_0.gguf", 512, List.of(), 1));
		MODELS.put("bge-reranker-v2-m3", new Spec("bge-reranker-v2-m3-Q8_0.gguf", 8192, ADD_SEP, 1));
		MODELS.put("jina-reranker-v2-base-multilingual",
				new Spec("jina-reranker-v2-base-multilingual-Q8_0.gguf", 1024, ADD_SEP, 1));
		// two outputs: the yes/no logits as the engine reports them
		MODELS.put("qwen3-reranker-0.6b", new Spec("qwen3-reranker-0.6b-q8_0.gguf", 40960, List.of(), 2));
		MODELS.put("gte-reranker-modernbert-base", new Spec("gte-reranker-modernbert-base-Q8_0.gguf", 8192, List.of(), 1));
		MODELS.put("ms-marco-minilm-l6-v2", new Spec("ms-marco-MiniLM-L6-v2-Q8_0.gguf", 512, List.of(), 1));
		MODELS.put("ms-marco-minilm-l12-v2", new Spec("ms-marco-MiniLM-L12-v2.Q8_0.gguf", 512, List.of(), 1));
	}

	record Pair(String id, String query, String document) {
	}

	record Run(List<int[]> ids, List<double[]> scores) {
	}

	static Path bin() {
		String env = System.getenv("LLAMA_CPP_BIN");
		return env != null && !env.isBlank() ? Path.of(env)
				: OracleFiles.kit().getParent().getParent().resolve("llama.cpp/llama.cpp/build/bin");
	}

	public static void main(String[] args) throws Exception {
		List<String> a = List.of(args);
		boolean copy = a.contains("--juno-copy");
		List<String> wanted = a.stream().filter(s -> !s.startsWith("--")).toList();
		if (wanted.isEmpty())
			wanted = List.copyOf(MODELS.keySet());
		if (!Files.isExecutable(bin().resolve("llama-embedding")))
			fail("missing " + bin().resolve("llama-embedding") + "; set LLAMA_CPP_BIN");
		Path fix = OracleFiles.kit().resolve("fixtures/rerank"), out = fix.resolve("reference");
		List<Pair> base = new ArrayList<>();
		for (String l : Files.readAllLines(fix.resolve("pairs.tsv"))) {
			if (l.isEmpty())
				continue;
			String[] f = l.split("\t", -1);
			base.add(new Pair(f[0], f[1], f[2]));
		}
		Files.createDirectories(out);
		for (String mid : wanted) {
			Spec s = MODELS.get(mid);
			Path model = OracleFiles.models().resolve(s.file());
			if (!Files.isRegularFile(model))
				fail("missing model " + model);
			Object[] lp = longPair(model, s);
			List<Pair> pairs = new ArrayList<>(base);
			pairs.add((Pair) lp[0]);
			Run r = embed(model, s.context(), s.extra(), pairs, true, s.outputs());
			StringBuilder p = new StringBuilder(), ids = new StringBuilder(), sc = new StringBuilder();
			for (int i = 0; i < pairs.size(); i++) {
				Pair x = pairs.get(i);
				p.append(x.id()).append('\t').append(x.query()).append('\t').append(x.document()).append('\n');
				ids.append(x.id()).append('\t').append(join(r.ids().get(i))).append('\n');
				sc.append(x.id()).append('\t');
				double[] v = r.scores().get(i);
				for (int j = 0; j < v.length; j++)
					sc.append(j == 0 ? "" : ",").append(OracleFiles.repr(v[j]));
				sc.append('\n');
			}
			Files.writeString(out.resolve(mid + ".pairs.tsv"), p);
			Files.writeString(out.resolve(mid + ".ids.tsv"), ids);
			Files.writeString(out.resolve(mid + ".scores.tsv"), sc);
			System.out.printf("== %s: %d pairs, long pair %d/%d tokens, %d output(s)%n", mid, pairs.size(), lp[1], lp[2],
					r.scores().get(0).length);
		}
		String build = exec(List.of("git", "-C", bin().resolve("../..").normalize().toString(), "rev-parse", "--short",
				"HEAD"), false)[0].strip();
		Files.writeString(out.resolve("README.tsv"), "generator\tRerankReference.java\nreference_build\t"
				+ (build.isEmpty() ? "unknown" : build) + "\ngenerated_utc\t"
				+ Instant.now().truncatedTo(ChronoUnit.SECONDS) + "\n");
		if (copy) {
			Path juno = OracleFiles.junoRoot();
			Path tok = juno.resolve("tokenizer/src/test/resources/rerank"), node = juno.resolve("node/src/test/resources/rerank");
			Files.createDirectories(tok);
			Files.createDirectories(node);
			for (String mid : wanted) {
				cp(out.resolve(mid + ".pairs.tsv"), tok);
				cp(out.resolve(mid + ".ids.tsv"), tok);
				cp(out.resolve(mid + ".ids.tsv"), node);
				cp(out.resolve(mid + ".scores.tsv"), node);
			}
			System.out.println("copied to " + tok + " and " + node);
		}
	}

	/** Runs the engine on the pairs: per-pair token ids (with {@code verbose}) and the first {@code outputs} scores. */
	static Run embed(Path model, int ctx, List<String> extra, List<Pair> pairs, boolean verbose, int outputs)
			throws IOException, InterruptedException {
		Path tmp = Files.createTempDirectory("rerank-ref");
		try {
			Path prompts = tmp.resolve("prompts.txt");
			List<String> lines = pairs.stream().map(x -> x.query() + "\t" + x.document()).toList();
			Files.writeString(prompts, String.join("\n", lines));
			String n = String.valueOf(Math.min(ctx, 8192));
			List<String> cmd = new ArrayList<>(List.of(bin().resolve("llama-embedding").toString(), "-m",
					model.toString(), "-f", prompts.toString(), "--pooling", "rank", "-c", n, "-b", n, "-ub", n,
					"--embd-normalize", "-1", "--embd-output-format", "array", "-t", "8"));
			if (verbose)
				cmd.add("--verbose-prompt");
			cmd.addAll(extra);
			String[] io = exec(cmd, true);
			String out = io[0], err = io[1];
			// one row per pair, n_embd wide; only the first `outputs` values are the classifier's
			int start = out.indexOf("[[");
			String[] rows = out.substring(start + 2, out.lastIndexOf("]]")).split("\\],\\[");
			List<double[]> scores = new ArrayList<>();
			for (String row : rows)
				scores.add(Arrays.stream(row.split(",")).limit(outputs).mapToDouble(x -> Double.parseDouble(x.strip()))
						.toArray());
			if (scores.size() != pairs.size())
				fail("expected " + pairs.size() + " score rows, got " + scores.size());
			List<int[]> ids = new ArrayList<>();
			if (verbose) {
				// stderr: "number of tokens in prompt = N" per prompt, in order; stdout, before the array, the N lines
				// "  <id> -> '<piece>'" of each prompt (a piece may hold a newline, so only line starts are matched)
				List<Integer> counts = new ArrayList<>();
				Matcher m = Pattern.compile("number of tokens in prompt = (\\d+)").matcher(err);
				while (m.find())
					counts.add(Integer.parseInt(m.group(1)));
				List<Integer> toks = new ArrayList<>();
				m = Pattern.compile("^\\s*(\\d+) -> '", Pattern.MULTILINE).matcher(out.substring(0, start));
				while (m.find())
					toks.add(Integer.parseInt(m.group(1)));
				int sum = counts.stream().mapToInt(Integer::intValue).sum();
				if (counts.size() != pairs.size() || sum != toks.size())
					fail("verbose prompt: " + counts.size() + " prompts, " + sum + " tokens announced, " + toks.size()
							+ " read");
				int at = 0;
				for (int c : counts) {
					ids.add(toks.subList(at, at + c).stream().mapToInt(Integer::intValue).toArray());
					at += c;
				}
			}
			return new Run(ids, scores);
		} finally {
			try (var s = Files.walk(tmp)) {
				s.sorted(java.util.Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
			}
		}
	}

	/** Token count of a text without special tokens (llama-tokenize). */
	static int count(Path model, String text) throws IOException, InterruptedException {
		Path tmp = Files.createTempFile("rerank-ref", ".txt");
		try {
			Files.writeString(tmp, text);
			String out = exec(List.of(bin().resolve("llama-tokenize").toString(), "-m", model.toString(), "-f",
					tmp.toString(), "--ids", "--no-bos", "--log-disable"), true)[0];
			String[] lines = out.strip().split("\n");
			String last = lines[lines.length - 1].strip().replaceAll("^\\[|\\]$", "");
			return (int) Arrays.stream(last.split(",")).filter(t -> !t.isBlank()).count();
		} finally {
			Files.deleteIfExists(tmp);
		}
	}

	/**
	 * The long pair cut so the whole pair fills min(context, LONG_CAP) tokens (binary search on words). Pair length
	 * = query tokens + document tokens + the pair form's own tokens, the last from one short engine run (the engine
	 * refuses a line longer than its batch, so it cannot be probed past the limit). Returns {pair, tokens, target}.
	 */
	static Object[] longPair(Path model, Spec s) throws IOException, InterruptedException {
		int target = Math.min(s.context(), LONG_CAP);
		List<String> one = Arrays.asList(Files.readString(OracleFiles.kit().resolve("fixtures/embeddings/corpus-long-2048.txt"))
				.strip().split("\\s+"));
		List<String> words = new ArrayList<>(one);
		words.addAll(one); // twice: some vocabularies need more words
		String probe = String.join(" ", words.subList(0, 8));
		Run r = embed(model, s.context(), s.extra(), List.of(new Pair("long", LONG_QUERY, probe)), true, 1);
		int q = count(model, LONG_QUERY);
		int overhead = r.ids().get(0).length - q - count(model, probe);
		int lo = 1, hi = words.size();
		String best = null;
		while (lo <= hi) { // largest prefix that fits
			int mid = (lo + hi) / 2;
			String doc = String.join(" ", words.subList(0, mid));
			if (q + count(model, doc) + overhead <= target) {
				best = doc;
				lo = mid + 1;
			} else
				hi = mid - 1;
		}
		if (best == null)
			fail("long pair does not fit " + target + " tokens");
		Pair p = new Pair("long", LONG_QUERY, best);
		r = embed(model, s.context(), s.extra(), List.of(p), true, 1);
		int n = r.ids().get(0).length;
		if (n < target - 8 || n > target)
			fail("long pair has " + n + " tokens, wanted up to " + target);
		return new Object[] { p, n, target };
	}

	/** stdout and stderr of a command; with {@code check}, a non-zero exit ends the tool. */
	static String[] exec(List<String> cmd, boolean check) throws IOException, InterruptedException {
		Path err = Files.createTempFile("rerank-ref", ".err");
		try {
			Process p = new ProcessBuilder(cmd).redirectError(err.toFile()).start();
			p.getOutputStream().close();
			String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
			int code = p.waitFor();
			String e = Files.readString(err, StandardCharsets.UTF_8);
			if (check && code != 0)
				fail("failed: " + String.join(" ", cmd.subList(0, Math.min(3, cmd.size()))) + " ...\n"
						+ e.substring(Math.max(0, e.length() - 3000)));
			return new String[] { out, e };
		} finally {
			Files.deleteIfExists(err);
		}
	}

	private static void cp(Path f, Path dir) throws IOException {
		Files.copy(f, dir.resolve(f.getFileName()), StandardCopyOption.REPLACE_EXISTING);
	}

	private static String join(int[] ids) {
		StringBuilder sb = new StringBuilder();
		for (int i = 0; i < ids.length; i++)
			sb.append(i == 0 ? "" : ",").append(ids[i]);
		return sb.toString();
	}

	static void fail(String msg) {
		System.err.println(msg);
		System.exit(1);
	}
}
