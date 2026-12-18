import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Float64 oracle vectors for the embedding models (maintainer tool). Computes every corpus text's pooled vector
 * with {@link Bert64}, an independent float64 implementation of the encoder read from the same GGUF file. The
 * correctness oracle for Juno's encoders: the reference engine rounds activations to Q8_0 for Q8_0 weights and
 * differs from exact math by up to about 5e-4 cosine on short texts, so it is compared with a looser bound.
 *
 * <pre>
 * java scripts/embeddings/EmbeddingOracle.java [--juno-copy] [--check] [model-id ...]
 * java scripts/embeddings/EmbeddingOracle.java --probe-resources
 * </pre>
 *
 * Input: {@code fixtures/embeddings/reference/<model-id>.ids.tsv} (from embedding-reference.sh). Output:
 * {@code <model-id>.oracle.tsv} beside it ({@code text_id <TAB> pooling <TAB> vector}, raw, not normalized); with
 * {@code --juno-copy} also into {@code $JUNO_ROOT/node/src/test/resources/embeddings/}. {@code --check} writes
 * nothing and prints the largest difference from the existing oracle file. {@code --probe-resources} computes
 * nothing: it writes the kit's probe resources {@code src/main/resources/cab/ml/juno/kit/embeddings/<model-id>.tsv}
 * (text id, text, oracle vector) for {@link #PROBE_TEXTS}. Models: {@code $JUNO_MODELS_DIR} or
 * {@code ~/.cache/juno/models}.
 */
public final class EmbeddingOracle {

	static final Map<String, String> MODELS = new LinkedHashMap<>();
	static {
		MODELS.put("nomic-embed-text-v1.5", "nomic-embed-text-v1.5.Q8_0.gguf");
		MODELS.put("bge-small-en-v1.5", "bge-small-en-v1.5-q8_0.gguf");
		MODELS.put("all-minilm-l6-v2", "all-MiniLM-L6-v2-Q8_0.gguf");
	}
	/** Short corpus texts the kit's embedding probes send: plain English, the question and its answer, accents, CJK. */
	static final List<String> PROBE_TEXTS = List.of("c01", "c03", "c04", "c06", "c09");

	public static void main(String[] args) throws Exception {
		List<String> a = List.of(args);
		Path ref = OracleFiles.kit().resolve("fixtures/embeddings/reference");
		if (a.contains("--probe-resources")) {
			probeResources(ref);
			return;
		}
		boolean copy = a.contains("--juno-copy"), check = a.contains("--check");
		List<String> wanted = a.stream().filter(s -> !s.startsWith("--")).toList();
		for (String mid : wanted.isEmpty() ? List.copyOf(MODELS.keySet()) : wanted) {
			List<String[]> rows = OracleFiles.ids(ref.resolve(mid + ".ids.tsv"));
			List<String> lines = new ArrayList<>();
			String pooling;
			int width;
			try (Gguf64 g = new Gguf64(OracleFiles.models().resolve(MODELS.get(mid)))) {
				Bert64 m = new Bert64(g);
				pooling = m.pooling();
				width = m.width;
				List<int[]> seqs = rows.stream().map(r -> OracleFiles.parseIds(r[1])).toList();
				List<double[][]> states = m.encode(seqs);
				for (int i = 0; i < rows.size(); i++) {
					double[] v = Bert64.pool(states.get(i), pooling);
					StringBuilder sb = new StringBuilder(rows.get(i)[0]).append('\t').append(pooling).append('\t');
					for (int j = 0; j < v.length; j++)
						sb.append(j == 0 ? "" : ",").append(OracleFiles.repr(v[j]));
					lines.add(sb.toString());
				}
			}
			Path out = ref.resolve(mid + ".oracle.tsv");
			if (check) {
				System.out.printf("== %s: %d texts, max |new - file| %.3g%n", mid, lines.size(), maxDiff(lines, out));
				continue;
			}
			Files.writeString(out, String.join("\n", lines) + "\n");
			System.out.printf("== %s: %d texts, dim %d, pooling %s%n", mid, lines.size(), width, pooling);
			if (copy) {
				Path dest = OracleFiles.junoRoot().resolve("node/src/test/resources/embeddings");
				Files.createDirectories(dest);
				Files.copy(out, dest.resolve(out.getFileName()), StandardCopyOption.REPLACE_EXISTING);
			}
		}
	}

	static double maxDiff(List<String> lines, Path file) throws Exception {
		Map<String, String> old = new LinkedHashMap<>();
		for (String l : Files.readAllLines(file))
			if (!l.isBlank())
				old.put(l.split("\t")[0], l.split("\t")[2]);
		double worst = 0;
		for (String l : lines) {
			String[] f = l.split("\t");
			String[] o = old.get(f[0]).split(","), n = f[2].split(",");
			if (o.length != n.length)
				return Double.POSITIVE_INFINITY;
			for (int i = 0; i < o.length; i++)
				worst = Math.max(worst, Math.abs(Double.parseDouble(o[i]) - Double.parseDouble(n[i])));
		}
		return worst;
	}

	static void probeResources(Path ref) throws Exception {
		Map<String, String> texts = new LinkedHashMap<>();
		for (String l : Files.readAllLines(ref.resolve("corpus.tsv")))
			if (!l.isBlank())
				texts.put(l.split("\t", 2)[0], l.split("\t", 2)[1]);
		Path dest = OracleFiles.kit().resolve("src/main/resources/cab/ml/juno/kit/embeddings");
		Files.createDirectories(dest);
		for (String mid : MODELS.keySet()) {
			Map<String, String> oracle = new LinkedHashMap<>();
			for (String l : Files.readAllLines(ref.resolve(mid + ".oracle.tsv")))
				if (!l.isBlank())
					oracle.put(l.split("\t")[0], l.split("\t")[2]);
			StringBuilder sb = new StringBuilder();
			for (String tid : PROBE_TEXTS)
				sb.append(tid).append('\t').append(texts.get(tid)).append('\t').append(oracle.get(tid)).append('\n');
			Files.writeString(dest.resolve(mid + ".tsv"), sb.toString());
			System.out.printf("== %s: %d probe texts%n", mid, PROBE_TEXTS.size());
		}
	}
}
