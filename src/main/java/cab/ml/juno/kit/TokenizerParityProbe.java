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
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.IntStream;

import cab.ml.juno.node.GgufReader;
import cab.ml.juno.tokenizer.GgufTokenizer;

/**
 * Token ids against the ids each model was trained on: every text of {@code fixtures/tokenizer/corpus.tsv} encoded by
 * Juno's tokenizer from the model file alone, compared with ids that come from sources other than Juno (the fixtures'
 * README names them). No weights are loaded. The lines of {@code known-divergences.tsv}, which Juno encodes differently
 * on purpose, must still differ: a line that no longer does has outlived its reason.
 *
 * <p>Args: {@code model.<catalog id>} per file; each is found in {@code files.tsv} by its name.
 */
final class TokenizerParityProbe implements KitProbe {

	/** What {@code files.tsv} says about a model file. */
	record FileEntry(String vocabulary, boolean addBos, int bosId) {

		/** The fixtures carry no opening BOS; a file that asks for one gets it once. */
		int[] withBos(int[] ids) {
			return !addBos || ids.length > 0 && ids[0] == bosId ? ids
					: IntStream.concat(IntStream.of(bosId), Arrays.stream(ids)).toArray();
		}
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("texts", corpus().size());
		for (Map.Entry<String, String> arg : args.entrySet()) {
			if (!arg.getKey().startsWith("model."))
				continue;
			Path file = Path.of(arg.getValue());
			try (GgufReader r = GgufReader.open(file)) {
				checks.add(compare(file.getFileName().toString(), GgufTokenizer.load(r)::encode));
				facts.put(file.getFileName().toString(), GgufTokenizer.describe(r));
			}
		}
		return new ProbeReport(id, ProbeKind.CHECK,
				!checks.isEmpty() && checks.stream().allMatch(ProbeReport.Check::passed), checks, List.of(), facts);
	}

	/** One check per file: every line equal to the expected ids but the listed ones, which must differ. */
	static ProbeReport.Check compare(String fileName, Function<String, int[]> encode) throws IOException {
		FileEntry entry = file(fileName);
		List<String> excused = rows("known-divergences.tsv").stream().filter(f -> f[0].equals(entry.vocabulary()))
				.flatMap(f -> Arrays.stream(f[2].split(","))).toList();
		Map<String, String> corpus = corpus();
		List<String> wrong = new ArrayList<>();
		for (String[] f : rows("expected/" + entry.vocabulary() + ".ids.tsv")) {
			int[] want = entry.withBos(Arrays.stream(f[1].split(",")).mapToInt(Integer::parseInt).toArray());
			if (Arrays.equals(encode.apply(corpus.get(f[0])), want) == excused.contains(f[0]))
				wrong.add(excused.contains(f[0]) ? f[0] + " (listed as different, but equal)" : f[0]);
		}
		return new ProbeReport.Check("token ids of " + fileName + " equal the trained ones", wrong.isEmpty(),
				wrong.isEmpty() ? (corpus.size() - excused.size()) + " of " + corpus.size() + " texts equal, " + excused.size()
						+ " different on purpose" : wrong.size() + " of " + corpus.size() + " texts wrong: " + wrong);
	}

	/** The entry of a file held to the corpus, by the file's name. */
	static FileEntry file(String name) throws IOException {
		return rows("files.tsv").stream().filter(f -> Path.of(f[0]).getFileName().toString().equals(name) && !f[1].equals("-"))
				.findFirst().map(f -> new FileEntry(f[1], !f[10].equals("false"), f[11].equals("-") ? -1 : Integer.parseInt(f[11])))
				.orElseThrow(() -> new IOException(name + " is not held to the token-id corpus (tokenizer/files.tsv)"));
	}

	/** Text id to text. */
	static Map<String, String> corpus() throws IOException {
		Map<String, String> out = new LinkedHashMap<>();
		for (String[] f : rows("corpus.tsv"))
			out.put(f[0], f[1].translateEscapes());
		return out;
	}

	static List<String[]> rows(String resource) throws IOException {
		try (InputStream in = TokenizerParityProbe.class.getResourceAsStream("tokenizer/" + resource)) {
			if (in == null)
				throw new IOException("tokenizer/" + resource + " is missing from the kit");
			return Arrays.stream(new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n"))
					.filter(l -> !l.isEmpty() && !l.startsWith("#")).map(l -> l.split("\t", -1)).toList();
		}
	}
}
