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
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pair token ids of a JinaBERT v1 reranker from its published {@code tokenizer.json} (maintainer tool; the source
 * independent of the GGUF that Juno reads): normalizer NFC + Lowercase, pre-tokenizer Whitespace
 * ({@code \w+|[^\w\s]+}), BPE (no byte-level, unknown -> {@code <unk>}), post-processor RobertaProcessing
 * ({@code <s> q </s></s> d </s>}). The long pair is cut, by whole words, so it fills min(context, 2048) tokens.
 *
 * <pre>
 * java scripts/embeddings/JinaTokens.java model-id
 * </pre>
 *
 * Reads {@code $JUNO_ORIGINALS_DIR/<model-id>/tokenizer.json} (via {@code jq}) and {@code fixtures/rerank/pairs.tsv};
 * writes {@code fixtures/rerank/reference/<model-id>.pairs.tsv} and {@code .ids.tsv}.
 */
public final class JinaTokens {

	private static final Pattern SPLIT = Pattern.compile("\\w+|[^\\w\\s]+", Pattern.UNICODE_CHARACTER_CLASS);
	static final int LONG_CAP = 2048;
	static final String LONG_QUERY = "How does Juno serve embeddings?";

	private final Map<String, Integer> vocab = new HashMap<>(), ranks = new HashMap<>();
	private final int bos, eos, unk;

	JinaTokens(Path tokenizerJson) throws IOException, InterruptedException {
		List<String> v = jq(".model.vocab | to_entries[] | \"\\(.value)\\t\\(.key)\"", tokenizerJson);
		for (String line : v) {
			int tab = line.indexOf('\t');
			vocab.put(line.substring(tab + 1), Integer.parseInt(line.substring(0, tab)));
		}
		List<String> m = jq(".model.merges[] | if type == \"array\" then join(\" \") else . end", tokenizerJson);
		for (int i = 0; i < m.size(); i++)
			ranks.putIfAbsent(m.get(i), i);
		bos = vocab.get("<s>");
		eos = vocab.get("</s>");
		unk = vocab.get("<unk>");
	}

	private static List<String> jq(String filter, Path file) throws IOException, InterruptedException {
		Process p = new ProcessBuilder("jq", "-r", filter, file.toString()).redirectErrorStream(false).start();
		byte[] out = p.getInputStream().readAllBytes();
		if (p.waitFor() != 0)
			throw new IOException("jq failed on " + file);
		List<String> lines = new ArrayList<>();
		for (String l : new String(out, StandardCharsets.UTF_8).split("\n", -1))
			if (!l.isEmpty())
				lines.add(l);
		return lines;
	}

	List<Integer> body(String text) {
		String norm = Normalizer.normalize(text, Normalizer.Form.NFC).toLowerCase(Locale.ROOT);
		List<Integer> out = new ArrayList<>();
		Matcher mt = SPLIT.matcher(norm);
		while (mt.find()) {
			List<String> sym = new ArrayList<>();
			mt.group().codePoints().forEach(cp -> sym.add(new String(Character.toChars(cp))));
			while (sym.size() > 1) {
				int best = -1, bestRank = Integer.MAX_VALUE;
				for (int i = 0; i + 1 < sym.size(); i++) {
					Integer r = ranks.get(sym.get(i) + " " + sym.get(i + 1));
					if (r != null && r < bestRank) {
						bestRank = r;
						best = i;
					}
				}
				if (best < 0)
					break;
				sym.set(best, sym.get(best) + sym.get(best + 1));
				sym.remove(best + 1);
			}
			for (String s : sym)
				out.add(vocab.getOrDefault(s, unk));
		}
		return out;
	}

	List<Integer> pair(String q, String d) {
		List<Integer> out = new ArrayList<>();
		out.add(bos);
		out.addAll(body(q));
		out.add(eos);
		out.add(eos);
		out.addAll(body(d));
		out.add(eos);
		return out;
	}

	public static void main(String[] args) throws Exception {
		if (args.length != 1)
			throw new IllegalArgumentException("usage: JinaTokens model-id");
		String mid = args[0];
		JinaTokens t = new JinaTokens(OracleFiles.originals().resolve(mid).resolve("tokenizer.json"));
		Path kit = OracleFiles.kit();
		List<String> pairs = new ArrayList<>(), ids = new ArrayList<>();
		for (String line : Files.readAllLines(kit.resolve("fixtures/rerank/pairs.tsv"))) {
			if (line.isBlank() || line.startsWith("#"))
				continue;
			String[] f = line.split("\t", -1);
			add(t, f[0], f[1], f[2], pairs, ids);
		}
		String one = Files.readString(kit.resolve("fixtures/embeddings/corpus-long-2048.txt")).strip();
		add(t, "long", LONG_QUERY, cut(t, LONG_QUERY, one + " " + one), pairs, ids); // the corpus twice, as RerankReference
		Path ref = kit.resolve("fixtures/rerank/reference");
		Files.writeString(ref.resolve(mid + ".pairs.tsv"), String.join("\n", pairs) + "\n");
		Files.writeString(ref.resolve(mid + ".ids.tsv"), String.join("\n", ids) + "\n");
		System.out.printf("== %s: %d pairs%n", mid, pairs.size());
	}

	private static void add(JinaTokens t, String id, String q, String d, List<String> pairs, List<String> ids) {
		pairs.add(id + "\t" + q + "\t" + d);
		ids.add(id + "\t" + String.join(",", t.pair(q, d).stream().map(String::valueOf).toList()));
	}

	/** The longest prefix of whole words of {@code doc} whose pair stays within the cap (binary search on words). */
	static String cut(JinaTokens t, String q, String doc) {
		String[] words = doc.split("\\s+");
		int lo = 1, hi = words.length;
		while (lo < hi) {
			int mid = (lo + hi + 1) / 2;
			if (t.pair(q, String.join(" ", java.util.Arrays.copyOf(words, mid))).size() <= LONG_CAP)
				lo = mid;
			else
				hi = mid - 1;
		}
		return String.join(" ", java.util.Arrays.copyOf(words, lo));
	}
}
