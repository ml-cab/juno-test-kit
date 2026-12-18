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

import java.io.IOException;
import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Encoder throughput of Juno against llama.cpp's llama-server (maintainer tool; replaces embedding-throughput.py).
 * For each model, serves the same file with each engine in turn (never both at once) on the same thread count and
 * times requests: embedding models {@code POST /v1/embeddings} with 32 inputs per request, rerankers
 * {@code POST /v1/rerank} with one query and 20 documents per request, at several input lengths. Reports input
 * tokens per second ({@code usage.prompt_tokens} of the response / wall time) per engine: the median of
 * {@code --reps} timed requests after {@code --warmup} untimed ones, min and max. Reported, not gated; the rerank
 * gate's figure is the {@code gate} length of bge-reranker-base (20 pairs of about 267 tokens).
 * <pre>
 * java scripts/embeddings/EncoderThroughput.java --out DIR [--threads 8] [--reps 5] [--warmup 2]
 *      [--engines juno,reference] [--juno-jvm "-Dkey=value ..."] [--label NAME] [model-id ...]
 * </pre>
 * Needs Juno built in {@code ../juno} (the {@code ./juno} launcher), llama-server in {@code LLAMA_CPP_BIN} (default
 * {@code ../llama.cpp/llama.cpp/build/bin} beside the workspace), the models flat in {@code JUNO_MODELS_DIR} or
 * {@code ~/.cache/juno/models}. Appends to {@code DIR/results.tsv}; one server log per engine and model.
 */
public final class EncoderThroughput {

	/** File, context, reranker, lengths (name -> approximate tokens per input or per document). */
	record Spec(String file, int context, boolean rerank, Map<String, Integer> lengths) {
	}

	static final Map<String, Spec> MODELS = new LinkedHashMap<>();
	static {
		Map<String, Integer> embed = new LinkedHashMap<>();
		embed.put("short", 16);
		embed.put("medium", 128);
		embed.put("long", 480);
		Map<String, Integer> embedLong = new LinkedHashMap<>(embed);
		MODELS.put("all-minilm-l6-v2", new Spec("all-MiniLM-L6-v2-Q8_0.gguf", 512, false, embed));
		MODELS.put("bge-small-en-v1.5", new Spec("bge-small-en-v1.5-q8_0.gguf", 512, false, embed));
		MODELS.put("nomic-embed-text-v1.5", new Spec("nomic-embed-text-v1.5.Q8_0.gguf", 2048, false, embedLong));
		Map<String, Integer> rerank = new LinkedHashMap<>();
		rerank.put("short", 24);
		rerank.put("medium", 120);
		rerank.put("gate", 175); // words per document: about 267 tokens per pair, the rerank gate's workload
		MODELS.put("bge-reranker-base", new Spec("bge-reranker-base-Q8_0.gguf", 512, true, rerank));
		MODELS.put("bge-reranker-v2-m3", new Spec("bge-reranker-v2-m3-Q8_0.gguf", 8192, true, rerank));
		MODELS.put("jina-reranker-v2-base-multilingual",
				new Spec("jina-reranker-v2-base-multilingual-Q8_0.gguf", 1024, true, rerank));
	}

	static final int EMBED_BATCH = 32, RERANK_DOCS = 20;
	static final String QUERY = "How does Juno serve embeddings?";
	/** Common words, one piece each in the English WordPiece vocabularies; the exact count comes from the response. */
	static final String[] WORDS = ("the of and to in is was for on with as at by from that this it are be he she they we "
			+ "you one two time year people way day man thing woman life child world school state family student group "
			+ "country problem hand part place case week company system program question work government number night "
			+ "point home water room mother area money story fact month lot right study book eye job word business issue")
			.split(" ");

	static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();

	public static void main(String[] args) throws Exception {
		Path script = Path.of(EncoderThroughput.class.getProtectionDomain().getCodeSource().getLocation().toURI());
		Path kit = locateKit(script);
		Path workspace = kit.getParent();
		Path juno = Path.of(env("JUNO_ROOT", workspace.resolve("juno").toString()));
		Path bin = Path.of(env("LLAMA_CPP_BIN", workspace.getParent().resolve("llama.cpp/llama.cpp/build/bin").toString()));
		Path store = Path.of(env("JUNO_MODELS_DIR", System.getProperty("user.home") + "/.cache/juno/models"));
		String out = null, label = "default", junoJvm = "";
		int threads = 8, reps = 5, warmup = 2;
		List<String> engines = List.of("juno", "reference");
		List<String> models = new ArrayList<>();
		for (int i = 0; i < args.length; i++) {
			switch (args[i]) {
			case "--out" -> out = args[++i];
			case "--threads" -> threads = Integer.parseInt(args[++i]);
			case "--reps" -> reps = Integer.parseInt(args[++i]);
			case "--warmup" -> warmup = Integer.parseInt(args[++i]);
			case "--engines" -> engines = Arrays.asList(args[++i].split(","));
			case "--juno-jvm" -> junoJvm = args[++i];
			case "--label" -> label = args[++i];
			default -> models.add(args[i]);
			}
		}
		if (out == null)
			fail("--out DIR is required");
		Path dir = Path.of(out);
		Files.createDirectories(dir);
		if (models.isEmpty())
			models.addAll(MODELS.keySet());
		List<String> rows = new ArrayList<>();
		for (String model : models) {
			Spec spec = MODELS.get(model);
			if (spec == null)
				fail("unknown model " + model + "; known: " + MODELS.keySet());
			Path file = store.resolve(spec.file());
			for (String engine : engines) {
				int port = freePort();
				Path log = dir.resolve(engine + "-" + label + "-" + model + ".log");
				Process p = serve(engine, file, spec, threads, port, log, juno, bin, junoJvm);
				try {
					waitReady(port, spec, p, log);
					for (var e : spec.lengths().entrySet()) {
						String body = body(spec, e.getValue());
						for (int w = 0; w < warmup; w++)
							post(port, spec, body);
						double[] rates = new double[reps];
						long prompt = 0;
						for (int r = 0; r < reps; r++) {
							long t0 = System.nanoTime();
							String resp = post(port, spec, body);
							double dt = (System.nanoTime() - t0) / 1e9;
							prompt = promptTokens(resp);
							rates[r] = prompt / dt;
						}
						Arrays.sort(rates);
						double med = reps % 2 == 1 ? rates[reps / 2] : (rates[reps / 2 - 1] + rates[reps / 2]) / 2;
						String row = String.join("\t", label, engine, model, e.getKey(), Long.toString(prompt),
								fmt(med), fmt(rates[0]), fmt(rates[reps - 1]));
						rows.add(row);
						System.out.printf(Locale.ROOT, "%-12s %-9s %-34s %-6s tokens %6d  %9.1f t/s (min %.1f, max %.1f)%n",
								label, engine, model, e.getKey(), prompt, med, rates[0], rates[reps - 1]);
					}
				} finally {
					p.destroy();
					if (!p.waitFor(30, java.util.concurrent.TimeUnit.SECONDS))
						p.destroyForcibly();
				}
			}
		}
		Path results = dir.resolve("results.tsv");
		StringBuilder sb = new StringBuilder();
		if (!Files.exists(results))
			sb.append("label\tengine\tmodel\tlength\tprompt_tokens\ttps_median\ttps_min\ttps_max\n");
		for (String r : rows)
			sb.append(r).append('\n');
		Files.writeString(results, sb.toString(), java.nio.file.StandardOpenOption.CREATE,
				java.nio.file.StandardOpenOption.APPEND);
	}

	static Path locateKit(Path from) {
		Path p = from.toAbsolutePath();
		while (p != null && !Files.exists(p.resolve("juno-kit.sh")))
			p = p.getParent();
		if (p == null)
			p = Path.of("").toAbsolutePath();
		return p;
	}

	static String env(String key, String def) {
		String v = System.getenv(key);
		return v == null || v.isBlank() ? def : v;
	}

	static void fail(String message) {
		System.err.println("ERROR: " + message);
		System.exit(2);
	}

	static String fmt(double d) {
		return String.format(Locale.ROOT, "%.1f", d);
	}

	static int freePort() throws IOException {
		try (ServerSocket s = new ServerSocket(0)) {
			return s.getLocalPort();
		}
	}

	/** Words {@code [seed, seed + n)} of the word list, as one text. */
	static String text(int words, int seed) {
		StringBuilder sb = new StringBuilder();
		for (int i = 0; i < Math.max(1, words); i++)
			sb.append(i == 0 ? "" : " ").append(WORDS[(seed + i) % WORDS.length]);
		return sb.toString();
	}

	static String quote(String s) {
		return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
	}

	/** The request body: 32 inputs of about {@code size} tokens, or one query and 20 documents of {@code size} words. */
	static String body(Spec spec, int size) {
		List<String> items = new ArrayList<>();
		int n = spec.rerank() ? RERANK_DOCS : EMBED_BATCH;
		for (int i = 0; i < n; i++)
			items.add(quote(text(spec.rerank() ? size : size - 2, i)));
		String list = "[" + String.join(", ", items) + "]";
		return spec.rerank() ? "{\"query\": " + quote(QUERY) + ", \"documents\": " + list + "}" : "{\"input\": " + list + "}";
	}

	static String post(int port, Spec spec, String body) throws IOException, InterruptedException {
		HttpRequest req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + (spec.rerank() ? "/v1/rerank" : "/v1/embeddings")))
				.header("Content-Type", "application/json").timeout(Duration.ofSeconds(600))
				.POST(HttpRequest.BodyPublishers.ofString(body)).build();
		HttpResponse<String> r = HTTP.send(req, HttpResponse.BodyHandlers.ofString());
		if (r.statusCode() != 200)
			throw new IOException("HTTP " + r.statusCode() + " on port " + port + ": "
					+ r.body().substring(0, Math.min(300, r.body().length())));
		return r.body();
	}

	static final Pattern PROMPT_TOKENS = Pattern.compile("\"prompt_tokens\"\\s*:\\s*(\\d+)");

	static long promptTokens(String json) {
		Matcher m = PROMPT_TOKENS.matcher(json);
		return m.find() ? Long.parseLong(m.group(1)) : 0;
	}

	static Process serve(String engine, Path file, Spec spec, int threads, int port, Path log, Path juno, Path bin,
			String junoJvm) throws IOException {
		List<String> cmd;
		ProcessBuilder pb;
		if (engine.equals("juno")) {
			cmd = List.of(juno.resolve("juno").toString(), "local", "--model-path", file.toString(), "--api-port",
					Integer.toString(port), "--cpu", "--threads", Integer.toString(threads));
			pb = new ProcessBuilder(cmd).directory(juno.toFile());
			if (!junoJvm.isBlank())
				pb.environment().merge("JUNO_JVM_OPTS", junoJvm, (a, b) -> (a + " " + b).strip());
			pb.redirectInput(ProcessBuilder.Redirect.PIPE); // the console reads stdin; keep it open
		} else {
			int ctx = spec.context(), slots = spec.rerank() ? RERANK_DOCS : EMBED_BATCH;
			cmd = new ArrayList<>(List.of(bin.resolve("llama-server").toString(), "-m", file.toString(), "--port",
					Integer.toString(port), "-t", Integer.toString(threads), "-c", Integer.toString(ctx * slots), "-b",
					Integer.toString(ctx), "-ub", Integer.toString(ctx), "-np", Integer.toString(slots)));
			cmd.add(spec.rerank() ? "--reranking" : "--embeddings");
			pb = new ProcessBuilder(cmd).redirectInput(ProcessBuilder.Redirect.from(new java.io.File("/dev/null")));
		}
		Files.writeString(log, (engine.equals("juno") && !junoJvm.isBlank() ? "JUNO_JVM_OPTS=" + junoJvm + " " : "")
				+ String.join(" ", cmd) + "\n");
		pb.redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(log.toFile()));
		return pb.start();
	}

	static void waitReady(int port, Spec spec, Process p, Path log) throws InterruptedException {
		String probe = spec.rerank() ? "{\"query\": \"ready\", \"documents\": [\"ready\"]}" : "{\"input\": [\"ready\"]}";
		long end = System.nanoTime() + 300_000_000_000L;
		while (System.nanoTime() < end) {
			if (!p.isAlive())
				fail("server exited " + p.exitValue() + "; see " + log);
			try {
				post(port, spec, probe);
				return;
			} catch (IOException e) { // not listening yet, or 503 while the model loads
				Thread.sleep(1000);
			}
		}
		fail("server did not answer within 300 s; see " + log);
	}
}
