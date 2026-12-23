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

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import cab.ml.juno.node.GgufReader;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.ChatTemplate;
import cab.ml.juno.tokenizer.GgufTokenizer;

/**
 * How long Juno takes to turn a long prompt into tokens, per model file: English text (the kit's quality text repeated)
 * at each of {@code words}, and the longest of them once more as a chat of 100-word turns, whose control tokens are cut
 * out of the text. Five encodes each after a warm-up, in one JVM; no weights are loaded. Encoding runs on one thread
 * before the first token is computed, so a time that grows with the square of the prompt shows here first.
 *
 * <p>Args: {@code model.<catalog id>} per file, {@code words} (comma-separated, default 2048,8192).
 */
final class EncodeTimeProbe implements KitProbe {

	private static final int WARM_UP = 20, REPETITIONS = 5, TURN_WORDS = 100;

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		List<Integer> sizes = List.of(args.getOrDefault("words", "2048,8192").split(",")).stream().map(Integer::parseInt)
				.toList();
		String text = QualityProbe.text();
		List<ProbeReport.Reading> readings = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		for (Map.Entry<String, String> arg : args.entrySet()) {
			if (!arg.getKey().startsWith("model."))
				continue;
			Path file = Path.of(arg.getValue());
			String name = file.getFileName().toString();
			GgufTokenizer tokenizer;
			try (GgufReader r = GgufReader.open(file)) {
				tokenizer = GgufTokenizer.load(r);
			}
			for (int i = 0; i < WARM_UP; i++)
				tokenizer.encode(words(text, sizes.get(0)));
			for (int size : sizes)
				readings.add(time(size + " words, " + name, words(text, size), tokenizer::encode, facts));
			int longest = sizes.get(sizes.size() - 1);
			readings.add(time(longest + " words in " + TURN_WORDS + "-word turns, " + name,
					chat(words(text, longest), name), tokenizer::encode, facts));
		}
		return new ProbeReport(id, ProbeKind.READING, null, List.of(), readings, facts);
	}

	static ProbeReport.Reading time(String name, String text, Function<String, int[]> encode, Map<String, Object> facts) {
		List<Double> ms = new ArrayList<>();
		int tokens = 0;
		for (int i = 0; i < REPETITIONS; i++) {
			long start = System.nanoTime();
			tokens = encode.apply(text).length;
			ms.add((System.nanoTime() - start) / 1e6);
		}
		facts.put("tokens, " + name, tokens);
		return new ProbeReport.Reading("encode " + name, "ms", ms, false, false);
	}

	/** The first {@code count} words of {@code text} repeated, with its own white space. */
	static String words(String text, int count) {
		String[] pieces = (text.endsWith("\n") ? text : text + "\n").split("(?<=\\s)(?=\\S)");
		StringBuilder out = new StringBuilder();
		for (int i = 0; i < count; i++)
			out.append(pieces[i % pieces.length]);
		return out.toString().stripTrailing();
	}

	/** The text as a conversation in the model family's own format. */
	private static String chat(String text, String fileName) {
		String[] words = text.split("\\s+");
		List<ChatMessage> turns = new ArrayList<>();
		for (int i = 0; i < words.length; i += TURN_WORDS) {
			String turn = String.join(" ", List.of(words).subList(i, Math.min(words.length, i + TURN_WORDS)));
			turns.add(turns.size() % 2 == 0 ? ChatMessage.user(turn) : ChatMessage.assistant(turn));
		}
		return ChatTemplate.forModelType(cab.ml.juno.player.ChatModelType.fromPath(fileName)).format(turns);
	}
}
