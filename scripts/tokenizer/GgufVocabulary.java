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

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * The metadata of a GGUF file, read without Juno: from a plain {@code .gguf}, or from the largest {@code .gguf} entry of
 * a llamafile. Each value is kept as the bytes the file stores, so two files can be compared by what they declare, and a
 * copy with the metadata and no tensors can be written for a tool that only needs the vocabulary.
 */
final class GgufVocabulary {

	/** What decides a text's token ids, besides the opening BOS. */
	private static final List<String> ENCODING_KEYS = List.of("tokenizer.ggml.model", "tokenizer.ggml.pre",
			"tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
			"tokenizer.ggml.add_space_prefix", "tokenizer.ggml.remove_extra_whitespaces",
			"tokenizer.ggml.unknown_token_id");

	private static final int MAGIC = 0x46554747;
	private static final int BOOL = 7, STRING = 8, ARRAY = 9;
	/** Bytes per element of the fixed-size value types, by type number; 0 for a string or an array. */
	private static final int[] SIZE = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

	private final boolean llamafile;
	private final int version;
	/** Key to the value's type number and bytes, as stored. */
	private final Map<String, byte[]> values = new LinkedHashMap<>();

	static GgufVocabulary read(Path file) throws IOException {
		byte[] head = new byte[4];
		try (InputStream in = Files.newInputStream(file)) {
			in.readNBytes(head, 0, 4);
		}
		if (ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN).getInt() == MAGIC)
			try (InputStream in = new BufferedInputStream(Files.newInputStream(file), 1 << 20)) {
				return new GgufVocabulary(in, false);
			}
		try (ZipFile zip = new ZipFile(file.toFile())) {
			ZipEntry model = zip.stream().filter(e -> e.getName().endsWith(".gguf"))
					.max((a, b) -> Long.compare(a.getSize(), b.getSize()))
					.orElseThrow(() -> new IOException(file.getFileName() + ": no .gguf entry"));
			try (InputStream in = new BufferedInputStream(zip.getInputStream(model), 1 << 20)) {
				return new GgufVocabulary(in, true);
			}
		}
	}

	private GgufVocabulary(InputStream in, boolean llamafile) throws IOException {
		this.llamafile = llamafile;
		if (little(in, 4).getInt() != MAGIC)
			throw new IOException("not a GGUF file");
		version = little(in, 4).getInt();
		little(in, 8); // tensor count: not needed for the vocabulary
		long keys = little(in, 8).getLong();
		for (long i = 0; i < keys; i++) {
			ByteArrayOutputStream name = new ByteArrayOutputStream();
			copyString(in, name);
			String key = new String(name.toByteArray(), 8, name.size() - 8, StandardCharsets.UTF_8);
			ByteArrayOutputStream value = new ByteArrayOutputStream();
			copyValue(in, value, copyInt(in, value));
			values.put(key, value.toByteArray());
		}
	}

	boolean isLlamafile() {
		return llamafile;
	}

	boolean has(String key) {
		return values.containsKey(key);
	}

	String string(String key) {
		ByteBuffer v = value(key, STRING);
		return v == null ? null : nextString(v);
	}

	/** The flag, or {@code null} when the file does not declare it. */
	Boolean flag(String key) {
		ByteBuffer v = value(key, BOOL);
		return v == null ? null : v.get() != 0;
	}

	/** A 32-bit integer value, or {@code -1} when the file does not declare it. */
	int integer(String key) {
		byte[] raw = values.get(key);
		return raw == null ? -1 : ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).getInt(4);
	}

	int arrayLength(String key) {
		ByteBuffer v = value(key, ARRAY);
		return v == null ? 0 : Math.toIntExact(v.getLong(v.position() + 4));
	}

	String[] strings(String key) {
		ByteBuffer v = value(key, ARRAY);
		v.getInt();
		String[] out = new String[Math.toIntExact(v.getLong())];
		for (int i = 0; i < out.length; i++)
			out[i] = nextString(v);
		return out;
	}

	/** The pieces the file declares unknown, control or user-defined: those a tokenizer may cut out of a text whole. */
	List<String> specialPieces() {
		String[] pieces = strings("tokenizer.ggml.tokens");
		ByteBuffer types = value("tokenizer.ggml.token_type", ARRAY);
		types.position(types.position() + 12);
		List<String> out = new ArrayList<>();
		for (String piece : pieces) {
			int type = types.getInt();
			if (type == 2 || type == 3 || type == 4)
				out.add(piece);
		}
		return out;
	}

	/** {@code none}, {@code zero} (every score is a zero, whatever number type stores it) or {@code set}. */
	String scores() {
		ByteBuffer v = value("tokenizer.ggml.scores", ARRAY);
		if (v == null)
			return "none";
		for (v.position(v.position() + 12); v.hasRemaining();)
			if (v.get() != 0)
				return "set";
		return "zero";
	}

	/** Equal for two files exactly when they declare the same vocabulary, merges, scores, types and split. */
	String fingerprint() {
		try {
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			for (String key : ENCODING_KEYS) {
				byte[] v = values.get(key);
				md.update((key + (v == null ? "-" : "+" + v.length)).getBytes(StandardCharsets.UTF_8));
				if (v != null)
					md.update(v);
			}
			return HexFormat.of().formatHex(md.digest(), 0, 8);
		} catch (NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}

	/**
	 * Writes the metadata with no tensors, which is all {@code llama-tokenize} loads.
	 *
	 * @param addSpacePrefix the value to declare for {@code tokenizer.ggml.add_space_prefix}, or {@code null} to keep
	 *                       what the file says
	 */
	void writeWithoutTensors(Path out, Boolean addSpacePrefix) throws IOException {
		Map<String, byte[]> kept = new LinkedHashMap<>(values);
		if (addSpacePrefix != null)
			kept.put("tokenizer.ggml.add_space_prefix", new byte[] { BOOL, 0, 0, 0, (byte) (addSpacePrefix ? 1 : 0) });
		try (DataOutputStream data = new DataOutputStream(Files.newOutputStream(out))) {
			long written = 24;
			data.write(ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN).putInt(MAGIC).putInt(version).putLong(0)
					.putLong(kept.size()).array());
			for (Map.Entry<String, byte[]> e : kept.entrySet()) {
				byte[] key = e.getKey().getBytes(StandardCharsets.UTF_8);
				data.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(key.length).array());
				data.write(key);
				data.write(e.getValue());
				written += 8 + key.length + e.getValue().length;
			}
			data.write(new byte[(int) (-written & 31)]);
		}
	}

	private ByteBuffer value(String key, int type) {
		byte[] raw = values.get(key);
		if (raw == null)
			return null;
		ByteBuffer v = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
		int declared = v.getInt();
		if (declared != type)
			throw new IllegalStateException(key + " has value type " + declared + ", not " + type);
		return v;
	}

	private static String nextString(ByteBuffer v) {
		byte[] b = new byte[Math.toIntExact(v.getLong())];
		v.get(b);
		return new String(b, StandardCharsets.UTF_8);
	}

	private static void copyValue(InputStream in, OutputStream out, int type) throws IOException {
		if (type == STRING) {
			copyString(in, out);
		} else if (type == ARRAY) {
			int element = copyInt(in, out);
			long count = copyLong(in, out);
			if (element == STRING || element == ARRAY)
				for (long i = 0; i < count; i++)
					copyValue(in, out, element);
			else
				copy(in, out, Math.multiplyExact(count, SIZE[element]));
		} else {
			copy(in, out, SIZE[type]);
		}
	}

	private static void copyString(InputStream in, OutputStream out) throws IOException {
		copy(in, out, copyLong(in, out));
	}

	private static int copyInt(InputStream in, OutputStream out) throws IOException {
		ByteBuffer b = little(in, 4);
		out.write(b.array());
		return b.getInt();
	}

	private static long copyLong(InputStream in, OutputStream out) throws IOException {
		ByteBuffer b = little(in, 8);
		out.write(b.array());
		return b.getLong();
	}

	private static void copy(InputStream in, OutputStream out, long bytes) throws IOException {
		out.write(little(in, Math.toIntExact(bytes)).array());
	}

	private static ByteBuffer little(InputStream in, int bytes) throws IOException {
		byte[] b = in.readNBytes(bytes);
		if (b.length < bytes)
			throw new EOFException("file ends inside its metadata");
		return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
	}
}
