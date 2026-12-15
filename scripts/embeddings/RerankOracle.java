import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Float64 oracle relevance scores for the rerankers (maintainer tool): every pair's score with {@link Bert64}, an
 * independent float64 implementation of the cross-encoder read from the same GGUF file. Families covered: {@code bert}
 * (XLM-RoBERTa rerankers: absolute positions from 0, one token type, separate or fused Q/K/V with biases, post-norm,
 * GELU in tanh form); head score = {@code cls.output . tanh(cls . x[0] + cls.bias) + cls.output.bias}; and
 * {@code qwen3} (Qwen3-Reranker, {@link Qwen3Decoder64}): the yes-minus-no log-odds of the last token. A model mapped to
 * no GGUF stands on its published weights instead ({@code $JUNO_ORIGINALS_DIR/<model-id>/model.safetensors} and
 * {@code config.json}, default {@code ~/.cache/juno/originals}): gte-multilingual-reranker-base ({@link Gte64}), whose
 * converted GGUF the reference engine does not run.
 *
 * <pre>
 * java scripts/embeddings/RerankOracle.java [--juno-copy] [--check] [--file-weights] [model-id ...]
 * </pre>
 *
 * {@code --file-weights} (a model on its published weights only): the same oracle on the public file's weights
 * ({@code <model-id>-Q8_0.gguf}; its rotary keys are not read, the published config gives them), written to
 * {@code <model-id>.file-oracle.tsv}: Juno's
 * float-path parity bound is scored against it, the quantization's own effect against the published-weights oracle
 * ({@code --file-weights --check}).
 *
 * Input: {@code fixtures/rerank/reference/<model-id>.ids.tsv} (from RerankReference.java). Output:
 * {@code <model-id>.oracle.tsv} beside it ({@code pair_id <TAB> score}); with {@code --juno-copy} also into
 * {@code $JUNO_ROOT/node/src/test/resources/rerank/}. {@code --check} writes nothing and prints the largest
 * difference from the existing oracle file. Models: {@code $JUNO_MODELS_DIR} or {@code ~/.cache/juno/models}.
 */
public final class RerankOracle {

	static final Map<String, String> MODELS = new LinkedHashMap<>();
	/** For {@code --file-weights}: the GGUF of a model mapped to its published weights, when not {@code <id>-Q8_0.gguf}. */
	static final Map<String, String> FILE_WEIGHTS = new LinkedHashMap<>();
	static {
		MODELS.put("bge-reranker-base", "bge-reranker-base-Q8_0.gguf");
		MODELS.put("bge-reranker-v2-m3", "bge-reranker-v2-m3-Q8_0.gguf");
		MODELS.put("jina-reranker-v2-base-multilingual", "jina-reranker-v2-base-multilingual-Q8_0.gguf");
		MODELS.put("qwen3-reranker-0.6b", "qwen3-reranker-0.6b-q8_0.gguf");
		MODELS.put("gte-reranker-modernbert-base", "gte-reranker-modernbert-base-Q8_0.gguf");
		MODELS.put("gte-multilingual-reranker-base", null); // original weights: Gte64
		MODELS.put("jina-reranker-v1-tiny-en", null); // published weights: Jina64 (the GGUF lost the pooler)
		MODELS.put("jina-reranker-v1-turbo-en", null);
		MODELS.put("ms-marco-minilm-l6-v2", null); // published weights: BertPair64 (the GGUF lost the pooler)
		MODELS.put("ms-marco-minilm-l12-v2", null);
		FILE_WEIGHTS.put("ms-marco-minilm-l6-v2", "ms-marco-MiniLM-L6-v2-Q8_0.gguf");
		FILE_WEIGHTS.put("ms-marco-minilm-l12-v2", "ms-marco-MiniLM-L12-v2.Q8_0.gguf");

	}

	public static void main(String[] args) throws Exception {
		List<String> a = List.of(args);
		boolean copy = a.contains("--juno-copy"), check = a.contains("--check"),
				fileWeights = a.contains("--file-weights");
		List<String> wanted = a.stream().filter(s -> !s.startsWith("--")).toList();
		Path ref = OracleFiles.kit().resolve("fixtures/rerank/reference");
		for (String mid : wanted.isEmpty() ? List.copyOf(MODELS.keySet()) : wanted) {
			List<String[]> rows = OracleFiles.ids(ref.resolve(mid + ".ids.tsv"));
			List<String> lines = new ArrayList<>();
			if (MODELS.get(mid) == null && fileWeights) { // the public GGUF's weights, the published config (its own rope keys unread)
				Path dir = OracleFiles.originals().resolve(mid);
				String file = FILE_WEIGHTS.getOrDefault(mid, mid + "-Q8_0.gguf");
				try (Gguf64 g = new Gguf64(OracleFiles.models().resolve(file))) {
					List<int[]> seqs = rows.stream().map(r -> OracleFiles.parseIds(r[1])).toList();
					double[] sc;
					if (mid.startsWith("ms-marco-minilm")) // the GGUF's weights, the published pooler it lacks
						try (SafeTensors64 st = new SafeTensors64(dir.resolve("model.safetensors"))) {
							sc = new BertPair64(g, st, 12, 102).scores(seqs);
						}
					else
						sc = new Gte64(g, dir.resolve("config.json")).scores(seqs);
					for (int i = 0; i < rows.size(); i++)
						lines.add(rows.get(i)[0] + "\t" + OracleFiles.repr(sc[i]));
				}
			} else if (MODELS.get(mid) == null) { // the published weights and config, not a GGUF
				Path dir = OracleFiles.originals().resolve(mid);
				try (SafeTensors64 st = new SafeTensors64(dir.resolve("model.safetensors"))) {
					List<int[]> seqs = rows.stream().map(r -> OracleFiles.parseIds(r[1])).toList();
					double[] sc = mid.startsWith("jina-reranker-v1") ? new Jina64(st, dir.resolve("config.json")).scores(seqs)
							: mid.startsWith("ms-marco-minilm") ? new BertPair64(st, 12, 102).scores(seqs) // config: 12 heads; [SEP] 102
							: new Gte64(st, dir.resolve("config.json")).scores(seqs);
					for (int i = 0; i < rows.size(); i++)
						lines.add(rows.get(i)[0] + "\t" + OracleFiles.repr(sc[i]));
				}
			} else
			try (Gguf64 g = new Gguf64(OracleFiles.models().resolve(MODELS.get(mid)))) {
				String arch = (String) g.meta("general.architecture");
				List<int[]> seqs = rows.stream().map(r -> OracleFiles.parseIds(r[1])).toList();
				if (arch.equals("modern-bert")) { // mean pooling, GELU head with a norm
					double[] sc = new ModernBert64(g).scores(seqs);
					for (int i = 0; i < rows.size(); i++)
						lines.add(rows.get(i)[0] + "\t" + OracleFiles.repr(sc[i]));
				} else 				if (arch.equals("qwen3")) { // decoder reranker: the yes-minus-no log-odds of the last token
					double[] sc = new Qwen3Decoder64(g).scores(seqs);
					for (int i = 0; i < rows.size(); i++)
						lines.add(rows.get(i)[0] + "\t" + OracleFiles.repr(sc[i]));
				} else {
					Bert64 m = new Bert64(g);
					if (!m.arch.equals("bert"))
						throw new IllegalArgumentException(mid + ": architecture " + m.arch + ", this oracle covers bert and qwen3");
					List<double[][]> states = m.encode(seqs);
					for (int i = 0; i < rows.size(); i++)
						lines.add(rows.get(i)[0] + "\t" + OracleFiles.repr(m.score(states.get(i))));
				}
			}
			Path oracleFile = ref.resolve(mid + (Bert64.EXACT_GELU && MODELS.get(mid) != null ? ".oracle-exact.tsv" : ".oracle.tsv"));
			Path out = fileWeights && MODELS.get(mid) == null ? ref.resolve(mid + ".file-oracle.tsv") : oracleFile;
			if (check) {
				out = oracleFile; // --file-weights --check: the Q8_0 weights' effect against the published weights
				Map<String, Double> old = new LinkedHashMap<>();
				for (String l : Files.readAllLines(out))
					if (!l.isBlank())
						old.put(l.split("\t")[0], Double.parseDouble(l.split("\t")[1]));
				double worst = 0;
				for (String l : lines)
					worst = Math.max(worst, Math.abs(old.get(l.split("\t")[0]) - Double.parseDouble(l.split("\t")[1])));
				System.out.printf("== %s: %d pairs, max |new - file| %.3g%n", mid, lines.size(), worst);
				continue;
			}
			Files.writeString(out, String.join("\n", lines) + "\n");
			System.out.printf("== %s: %d pairs%n", mid, lines.size());
			if (copy) {
				Path dest = OracleFiles.junoRoot().resolve("node/src/test/resources/rerank");
				Files.createDirectories(dest);
				Files.copy(out, dest.resolve(out.getFileName()), StandardCopyOption.REPLACE_EXISTING);
			}
		}
	}
}
