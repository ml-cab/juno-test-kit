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
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Expected token ids for the tokenizer fixtures (maintainer tool, needs {@code jq}). Writes, from
 * {@code fixtures/tokenizer/corpus.tsv}:
 * <ul>
 * <li>{@code files.tsv}: every model file under the model directory, what it declares, and its vocabulary;</li>
 * <li>{@code expected/<vocabulary>.ids.tsv}: the ids each vocabulary's oracle gives, one line per corpus text;</li>
 * <li>{@code readings/<name>.ids.tsv}: what the reference tool gives where it is <em>not</em> the oracle;</li>
 * <li>{@code oracles.tsv}: the oracle and the readings per vocabulary, and the reference tool's build.</li>
 * </ul>
 * No id comes from Juno, and none carries the opening BOS. The reference tool treats some pieces as control tokens by
 * their name, whatever type the file declares ({@code </s>} in Qwen's vocabulary); a text that holds no piece the file declares
 * special is therefore run as plain text.
 *
 * <pre>
 * java scripts/tokenizer/TokenizerReference.java [--check] [--juno-copy]
 * </pre>
 *
 * {@code --check} compares with the files on disk and writes nothing; {@code --juno-copy} also copies the corpus, the
 * expected ids, {@code files.tsv} and {@code known-divergences.tsv} into Juno's {@code tokenizer} test resources.
 *
 * <p>Environment: {@code JUNO_MODELS_DIR} (default {@code ../models} beside the kit), {@code LLAMA_CPP_BIN} (directory of
 * {@code llama-tokenize}), {@code GPT2_VOCAB_GGUF} (GPT-2's vocabulary file), {@code JUNO_ROOT} (default {@code ../juno}).
 */
public final class TokenizerReference {

	private static final Path KIT = Path.of(System.getProperty("jdk.launcher.sourcefile", "scripts/tokenizer/x"))
			.toAbsolutePath().getParent().getParent().getParent();
	private static final Path WORKSPACE = KIT.getParent();
	private static final Path FIXTURES = KIT.resolve("fixtures/tokenizer");
	private static final Path MODELS = env("JUNO_MODELS_DIR", WORKSPACE.resolve("models"));
	private static final Path TOOL = env("LLAMA_CPP_BIN", WORKSPACE.resolve("llama.cpp-bin/llama-b9551"))
			.resolve("llama-tokenize");
	private static final Path GPT2 = env("GPT2_VOCAB_GGUF", WORKSPACE.resolve("llama.cpp/models/ggml-vocab-gpt-2.gguf"));

	private static final String TINYLLAMA_F16 = "mradermacher_TinyLlama-1.1B-Chat-v1.0-GGUF/TinyLlama-1.1B-Chat-v1.0.f16.gguf";

	/** A run of the reference tool on one file; {@code prefix} overrides what the file says about the leading space. */
	private record ToolRun(String name, Path file, Boolean prefix) {
		static ToolRun on(String file) {
			return new ToolRun(null, MODELS.resolve(file), null);
		}

		String describe() {
			return "llama-tokenize on " + file.getFileName()
					+ (prefix == null ? "" : ", add_space_prefix declared " + prefix);
		}
	}

	/** @param published directory of the published tokenizer: the oracle when {@code oracle} is {@code null}, else a reading */
	private record Vocabulary(String id, String file, String published, ToolRun oracle, List<ToolRun> readings) {
	}

	private static Vocabulary byTool(String id, String file) {
		return new Vocabulary(id, file, null, ToolRun.on(file), List.of());
	}

	private static final List<Vocabulary> VOCABULARIES = List.of(
			byTool("tinyllama", TINYLLAMA_F16),
			// every merge score is zero in this file: the same model with its scores is the oracle
			new Vocabulary("tinyllama-zero-scores", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", null, ToolRun.on(TINYLLAMA_F16),
					List.of(new ToolRun("tinyllama-zero-scores.tool", MODELS.resolve("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
							null))),
			byTool("llama-1-30b", "llama-1-30b.Q4_K_M.gguf"),
			byTool("llava-1.6-mistral-7b", "llava-v1.6-mistral-7b.Q4_K_M.gguf"),
			// the file declares add_space_prefix = false, the model's tokenizer.model add_dummy_prefix = true for every text;
			// its published tokenizer.json adds no second mark before a space, nor any after a special token
			new Vocabulary("mistral-7b-v0.1", "mistral-7b-instruct-v0.1-q4_k_m.gguf", "mistralai_Mistral-7B-Instruct-v0.1",
					new ToolRun(null, MODELS.resolve("mistral-7b-instruct-v0.1-q4_k_m.gguf"), true),
					List.of(new ToolRun("mistral-7b-v0.1.tool", MODELS.resolve("mistral-7b-instruct-v0.1-q4_k_m.gguf"), null))),
			byTool("mistral-7b-v0.2", "mistral-7b-instruct-v0.2.Q2_K.llamafile"),
			byTool("phi-3", "Phi-3.5-mini-instruct-Q4_K_M.gguf"),
			byTool("tinymixtral", "TinyMixtral-4x248M-MoE.Q4_K_M.gguf"),
			byTool("llama-3.2", "QuantFactory_Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct.Q4_0.gguf"),
			byTool("qwen2.5", "qwen2.5-3b-instruct-q4_k_m.gguf"),
			byTool("qwen3", "Qwen3-1.7B-Q4_K_M.gguf"),
			byTool("qwen3-reranker", "qwen3-reranker-0.6b-q8_0.gguf"),
			// a reranker, held here for its added pieces: runs of spaces, as in Phi-2's vocabulary
			byTool("modern-bert", "gte-reranker-modernbert-base-Q8_0.gguf"),
			// GPT-2's vocabulary with 38 added tokens for runs of spaces and tabs; the files declare no split
			new Vocabulary("phi-2", "phi-2.Q4_K_M.gguf", "microsoft_phi-2", null,
					List.of(new ToolRun("phi-2.tool", MODELS.resolve("phi-2.Q4_K_M.gguf"), null),
							new ToolRun("phi-2.tool-gpt-2-vocabulary", GPT2, null))));

	public static void main(String[] args) throws Exception {
		List<String> options = List.of(args);
		if (!List.of("--check", "--juno-copy").containsAll(options))
			throw new IllegalArgumentException("usage: TokenizerReference [--check] [--juno-copy]");
		Map<String, String> corpus = corpus();
		Path work = Files.createTempDirectory("tokenizer-reference");
		Map<Path, String> outputs = new LinkedHashMap<>();
		try (ExecutorService pool = Executors.newFixedThreadPool(Math.max(1, Runtime.getRuntime().availableProcessors() / 2))) {
			outputs.put(FIXTURES.resolve("files.tsv"), files());
			outputs.put(FIXTURES.resolve("oracles.tsv"), oracles());
			for (Vocabulary v : VOCABULARIES) {
				String expected = v.oracle() != null ? run(v.oracle(), corpus, work, pool) : published(v.published(), corpus);
				outputs.put(FIXTURES.resolve("expected/" + v.id() + ".ids.tsv"), expected);
				if (v.oracle() != null && v.published() != null)
					outputs.put(FIXTURES.resolve("readings/" + v.id() + ".published.ids.tsv"), published(v.published(), corpus));
				for (ToolRun reading : v.readings())
					outputs.put(FIXTURES.resolve("readings/" + reading.name() + ".ids.tsv"), run(reading, corpus, work, pool));
				System.out.println("== " + v.id() + ": " + corpus.size() + " texts");
			}
		} finally {
			try (Stream<Path> left = Files.walk(work)) {
				for (Path p : left.sorted((a, b) -> b.compareTo(a)).toList())
					Files.delete(p);
			}
		}
		if (options.contains("--check")) {
			List<Path> stale = new ArrayList<>();
			for (Map.Entry<Path, String> e : outputs.entrySet())
				if (!Files.exists(e.getKey()) || !Files.readString(e.getKey()).equals(e.getValue()))
					stale.add(KIT.relativize(e.getKey()));
			System.out.println(stale.isEmpty() ? "check: " + outputs.size() + " files equal" : "check: differ: " + stale);
			System.exit(stale.isEmpty() ? 0 : 1);
		}
		for (Map.Entry<Path, String> e : outputs.entrySet()) {
			Files.createDirectories(e.getKey().getParent());
			Files.writeString(e.getKey(), e.getValue());
		}
		if (options.contains("--juno-copy"))
			junoCopy();
	}

	/** Text id to text, in corpus order. */
	private static Map<String, String> corpus() throws IOException {
		Map<String, String> out = new LinkedHashMap<>();
		for (String line : Files.readString(FIXTURES.resolve("corpus.tsv")).split("\n")) {
			if (line.isEmpty() || line.startsWith("#"))
				continue;
			int tab = line.indexOf('\t');
			if (out.put(line.substring(0, tab), line.substring(tab + 1).translateEscapes()) != null)
				throw new IOException("text id used twice: " + line.substring(0, tab));
		}
		return out;
	}

	private static String run(ToolRun run, Map<String, String> corpus, Path work, ExecutorService pool) throws Exception {
		Path model = run.file();
		if (!Files.exists(model))
			throw new IOException("missing " + model.getFileName());
		GgufVocabulary vocabulary = GgufVocabulary.read(model);
		if (vocabulary.isLlamafile() || run.prefix() != null) {
			model = Files.createTempFile(work, "vocabulary", ".gguf");
			vocabulary.writeWithoutTensors(model, run.prefix());
		}
		Path file = model;
		List<String> specials = vocabulary.specialPieces();
		Map<String, Future<String>> ids = new LinkedHashMap<>();
		corpus.forEach((id, text) -> ids.put(id, pool.submit(() -> {
			Path input = Files.createTempFile(work, "text", ".txt");
			Files.writeString(input, text);
			Process p = new ProcessBuilder(TOOL.toString(), "-m", file.toString(), "-f", input.toString(), "--ids", "--no-bos",
					"--no-escape", "--log-disable", specials.stream().anyMatch(text::contains) ? "--ids" : "--no-parse-special")
					.redirectError(ProcessBuilder.Redirect.DISCARD).start();
			String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).strip();
			if (p.waitFor() != 0 || !out.matches("\\[[0-9, ]*]"))
				throw new IOException("llama-tokenize failed on " + id + " with " + file.getFileName());
			return out.substring(1, out.length() - 1).replace(" ", "");
		})));
		StringBuilder out = new StringBuilder();
		for (Map.Entry<String, Future<String>> e : ids.entrySet())
			out.append(e.getKey()).append('\t').append(e.getValue().get()).append('\n');
		return out.toString();
	}

	private static String published(String directory, Map<String, String> corpus) throws Exception {
		PublishedTokenizer tokenizer = new PublishedTokenizer(MODELS.resolve(directory).resolve("tokenizer.json"));
		return corpus.entrySet().stream().map(e -> e.getKey() + "\t"
				+ tokenizer.encode(e.getValue()).stream().map(String::valueOf).collect(Collectors.joining(",")) + "\n")
				.collect(Collectors.joining());
	}

	private static String files() throws IOException {
		Map<String, String> vocabularyOf = new LinkedHashMap<>();
		for (Vocabulary v : VOCABULARIES)
			vocabularyOf.put(GgufVocabulary.read(MODELS.resolve(v.file())).fingerprint(), v.id());
		StringBuilder out = new StringBuilder("# file\tvocabulary (- = not held to this corpus)\tfingerprint\tarchitecture"
				+ "\tmodel\tpre\ttokens\tscores\tmerges\tadd_space_prefix\tadd_bos_token\tbos_token_id\n");
		List<Path> models;
		try (Stream<Path> all = Files.walk(MODELS)) {
			models = all.filter(p -> p.toString().endsWith(".gguf") || p.toString().endsWith(".llamafile")).sorted().toList();
		}
		for (Path file : models) {
			GgufVocabulary g = GgufVocabulary.read(file);
			if (!g.has("tokenizer.ggml.tokens"))
				continue; // a projector file
			String print = g.fingerprint();
			out.append(String.join("\t", MODELS.relativize(file).toString(), vocabularyOf.getOrDefault(print, "-"), print,
					g.string("general.architecture"), g.string("tokenizer.ggml.model"), said(g.string("tokenizer.ggml.pre")),
					said(g.arrayLength("tokenizer.ggml.tokens")), g.scores(), said(g.arrayLength("tokenizer.ggml.merges")),
					said(g.flag("tokenizer.ggml.add_space_prefix")), said(g.flag("tokenizer.ggml.add_bos_token")),
					said(g.has("tokenizer.ggml.bos_token_id") ? g.integer("tokenizer.ggml.bos_token_id") : null))).append('\n');
		}
		return out.toString();
	}

	private static String said(Object declared) {
		return declared == null ? "-" : declared.toString();
	}

	private static String oracles() throws Exception {
		Process p = new ProcessBuilder(TOOL.resolveSibling("llama").toString(), "version").redirectErrorStream(true).start();
		String build = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).strip();
		p.waitFor();
		StringBuilder out = new StringBuilder("# llama-tokenize " + build + "\n# vocabulary\toracle\treadings, not the oracle\n");
		for (Vocabulary v : VOCABULARIES)
			out.append(v.id()).append('\t')
					.append(v.oracle() != null ? v.oracle().describe() : "published tokenizer.json, " + v.published()).append('\t')
					.append(readings(v)).append('\n');
		return out.toString();
	}

	private static String readings(Vocabulary v) {
		List<String> all = new ArrayList<>();
		if (v.oracle() != null && v.published() != null)
			all.add(v.id() + ".published: published tokenizer.json, " + v.published());
		v.readings().forEach(r -> all.add(r.name() + ": " + r.describe()));
		return all.isEmpty() ? "-" : String.join("; ", all);
	}

	private static void junoCopy() throws IOException {
		Path to = env("JUNO_ROOT", WORKSPACE.resolve("juno")).resolve("tokenizer/src/test/resources/token-ids");
		Files.createDirectories(to.resolve("expected"));
		for (String name : List.of("corpus.tsv", "files.tsv", "known-divergences.tsv"))
			Files.copy(FIXTURES.resolve(name), to.resolve(name), StandardCopyOption.REPLACE_EXISTING);
		for (Vocabulary v : VOCABULARIES)
			Files.copy(FIXTURES.resolve("expected/" + v.id() + ".ids.tsv"), to.resolve("expected/" + v.id() + ".ids.tsv"),
					StandardCopyOption.REPLACE_EXISTING);
		System.out.println("copied to " + WORKSPACE.relativize(to));
	}

	private static Path env(String name, Path otherwise) {
		String value = System.getenv(name);
		return value == null || value.isBlank() ? otherwise : Path.of(value);
	}
}
