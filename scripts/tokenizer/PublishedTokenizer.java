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
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Runs a model's published {@code tokenizer.json}: the source of expected token ids that depends neither on Juno nor on
 * what a converter wrote into a GGUF file. Read with {@code jq}; nothing here is taken from Juno.
 *
 * <p>Two pipelines are implemented, the ones the fixtures need, and any other is refused:
 * <ul>
 * <li>{@code ByteLevel} with its regular expression (Phi-2): GPT-2's split, bytes as characters, BPE;</li>
 * <li>{@code Metaspace} with {@code prepend_scheme = first}, no split, and byte fallback (Mistral 7B v0.1): spaces become
 * U+2581, and one is put before the text only where the text starts and only if it does not start with one already.</li>
 * </ul>
 * Added tokens are cut out first, the leftmost, then the longest: those with {@code normalized = false} before the
 * others, as the format defines. The opening BOS of a post-processor is not added.
 */
final class PublishedTokenizer {

	/** The expression the {@code ByteLevel} pre-tokenizer applies; {@code \s} covers Unicode white space there too. */
	private static final Pattern BYTE_LEVEL = Pattern.compile(
			"'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",
			Pattern.UNICODE_CHARACTER_CLASS);
	private static final String SPACE_MARK = "\u2581";

	private final boolean byteLevel;
	private final Map<String, Integer> vocab = new HashMap<>();
	/** Pair of ids (left in the high half) to {rank, merged id}. */
	private final Map<Long, int[]> merges = new HashMap<>();
	private final Map<String, Integer> literalTokens = new HashMap<>();
	private final Map<String, Integer> normalizedTokens = new HashMap<>();

	PublishedTokenizer(Path json) throws IOException, InterruptedException {
		String pipeline = jq("[.normalizer, .pre_tokenizer.type, .pre_tokenizer.add_prefix_space, .pre_tokenizer.use_regex,"
				+ " .pre_tokenizer.prepend_scheme, .pre_tokenizer.split, .model.type, .model.byte_fallback] | tojson", json).get(0);
		byteLevel = switch (pipeline) {
		case "[null,\"ByteLevel\",false,true,null,null,\"BPE\",false]" -> true;
		case "[null,\"Metaspace\",null,null,\"first\",false,\"BPE\",true]" -> false;
		default -> throw new IOException("no implementation for the pipeline " + pipeline);
		};
		for (String line : jq(".model.vocab | to_entries[] | \"\\(.value) \\(.key | @base64)\"", json))
			vocab.put(text(line.substring(line.indexOf(' ') + 1)), Integer.parseInt(line.substring(0, line.indexOf(' '))));
		List<String> pairs = jq(".model.merges[] | if type == \"array\" then . else split(\" \") end"
				+ " | if length == 2 then map(@base64) | join(\" \") else error(\"merge is not a pair\") end", json);
		for (int rank = 0; rank < pairs.size(); rank++) {
			String[] pair = pairs.get(rank).split(" ");
			String left = text(pair[0]), right = text(pair[1]);
			merges.putIfAbsent(key(vocab.get(left), vocab.get(right)), new int[] { rank, vocab.get(left + right) });
		}
		for (String line : jq(".added_tokens[] | if .single_word or .lstrip or .rstrip then error(\"added token option\")"
				+ " else \"\\(.normalized) \\(.id) \\(.content | @base64)\" end", json)) {
			String[] f = line.split(" ");
			(f[0].equals("true") ? normalizedTokens : literalTokens).put(text(f[2]), Integer.parseInt(f[1]));
		}
	}

	/** The text's ids, without an opening BOS. */
	List<Integer> encode(String text) {
		List<Integer> out = new ArrayList<>();
		cut(text, 0, literalTokens, out,
				(piece, start) -> cut(piece, start, normalizedTokens, out, (rest, at) -> encodePlain(rest, at, out)));
		return out;
	}

	private interface Plain {
		/** @param start the piece's offset in the whole text */
		void accept(String piece, int start);
	}

	/** Adds the id of every token of {@code tokens} found in {@code text} and hands what lies between them on. */
	private static void cut(String text, int start, Map<String, Integer> tokens, List<Integer> out, Plain between) {
		List<String> longestFirst = tokens.keySet().stream().sorted(Comparator.comparingInt(String::length).reversed())
				.toList();
		int plainFrom = 0;
		for (int i = 0; i < text.length();) {
			int at = i;
			String token = longestFirst.stream().filter(t -> text.startsWith(t, at)).findFirst().orElse(null);
			if (token == null) {
				i++;
				continue;
			}
			if (i > plainFrom)
				between.accept(text.substring(plainFrom, i), start + plainFrom);
			out.add(tokens.get(token));
			i += token.length();
			plainFrom = i;
		}
		if (plainFrom < text.length())
			between.accept(text.substring(plainFrom), start + plainFrom);
	}

	private void encodePlain(String text, int start, List<Integer> out) {
		if (byteLevel) {
			Matcher m = BYTE_LEVEL.matcher(text);
			int end = 0;
			while (m.find()) {
				if (m.start() != end)
					throw new IllegalStateException("the split skipped text at " + end);
				merge(byteCharacters(m.group()), out);
				end = m.end();
			}
			if (end != text.length())
				throw new IllegalStateException("the split skipped text at " + end);
			return;
		}
		String marked = text.replace(" ", SPACE_MARK);
		if (start == 0 && !marked.startsWith(SPACE_MARK))
			marked = SPACE_MARK + marked;
		merge(marked, out);
	}

	/** BPE: the pair with the lowest rank is merged first, the leftmost of equals, until no pair is in the list. */
	private void merge(String text, List<Integer> out) {
		int[] ids = text.codePoints().mapToObj(Character::toString).flatMapToInt(this::symbols).toArray();
		int n = ids.length;
		int[] rank = new int[n];
		for (int i = 0; i < n; i++)
			rank[i] = rank(ids, i, n);
		while (true) {
			int best = -1;
			for (int i = 0; i < n - 1; i++)
				if (rank[i] != Integer.MAX_VALUE && (best < 0 || rank[i] < rank[best]))
					best = i;
			if (best < 0)
				break;
			ids[best] = merges.get(key(ids[best], ids[best + 1]))[1];
			System.arraycopy(ids, best + 2, ids, best + 1, n - best - 2);
			System.arraycopy(rank, best + 2, rank, best + 1, n - best - 2);
			n--;
			rank[best] = rank(ids, best, n);
			if (best > 0)
				rank[best - 1] = rank(ids, best - 1, n);
		}
		Arrays.stream(ids, 0, n).forEach(out::add);
	}

	private int rank(int[] ids, int i, int n) {
		int[] merge = i + 1 < n ? merges.get(key(ids[i], ids[i + 1])) : null;
		return merge == null ? Integer.MAX_VALUE : merge[0];
	}

	/** The id of one character, or of its UTF-8 bytes when the vocabulary lacks the character. */
	private java.util.stream.IntStream symbols(String character) {
		Integer id = vocab.get(character);
		if (id != null)
			return java.util.stream.IntStream.of(id);
		byte[] bytes = character.getBytes(StandardCharsets.UTF_8);
		return java.util.stream.IntStream.range(0, bytes.length).map(i -> {
			Integer b = vocab.get(String.format("<0x%02X>", bytes[i] & 0xFF));
			if (b == null)
				throw new IllegalStateException("no token for a byte of " + character);
			return b;
		});
	}

	/** GPT-2's bytes-as-characters form: printable Latin-1 bytes are themselves, the others follow from U+0100. */
	private static String byteCharacters(String text) {
		StringBuilder out = new StringBuilder();
		for (byte b : text.getBytes(StandardCharsets.UTF_8)) {
			int value = b & 0xFF, shifted = 0;
			if (printable(value)) {
				out.append((char) value);
				continue;
			}
			for (int v = 0; v < value; v++)
				if (!printable(v))
					shifted++;
			out.append((char) (256 + shifted));
		}
		return out.toString();
	}

	private static boolean printable(int b) {
		return b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE;
	}

	private static long key(int left, int right) {
		return (long) left << 32 | right;
	}

	private static String text(String base64) {
		return new String(Base64.getDecoder().decode(base64), StandardCharsets.UTF_8);
	}

	private static List<String> jq(String filter, Path file) throws IOException, InterruptedException {
		Process p = new ProcessBuilder("jq", "-r", filter, file.toString()).redirectError(ProcessBuilder.Redirect.INHERIT)
				.start();
		List<String> lines = new String(p.getInputStream().readAllBytes(), StandardCharsets.US_ASCII).lines().toList();
		if (p.waitFor() != 0)
			throw new IOException("jq failed on " + file.getFileName());
		return lines;
	}
}
