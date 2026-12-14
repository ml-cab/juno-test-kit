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

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Writes a copy of a GGUF whose rotary metadata states the published model's linear RoPE scaling (maintainer tool):
 * {@code <arch>.rope.freq_base} set to the original config's {@code rope_theta}, {@code <arch>.rope.scaling.type}
 * linear, and {@code <arch>.rope.scaling.factor} added from its {@code factor}. Every other key, every tensor record
 * and the whole data section are copied byte for byte (tensor offsets are relative to the data section, which is
 * re-aligned after the longer header). Written for gte-multilingual-reranker-base, whose public files carry one folded
 * base (165369.25) instead; the oracle ({@code Gte64}, on the published weights) is the check.
 *
 * <pre>
 * java scripts/embeddings/GgufRopeFix.java in.gguf original-config.json out.gguf
 * </pre>
 *
 * Prints the new file's size and SHA-256 (for the model list). Refuses an existing output file.
 */
public final class GgufRopeFix {

	private static final int F32 = 6, STRING = 8, ARRAY = 9, U32 = 4;

	public static void main(String[] args) throws Exception {
		if (args.length != 3)
			throw new IllegalArgumentException("usage: GgufRopeFix in.gguf original-config.json out.gguf");
		Path in = Path.of(args[0]), out = Path.of(args[2]);
		if (Files.exists(out))
			throw new IllegalArgumentException(out + " exists: this tool does not overwrite");
		String cfg = Files.readString(Path.of(args[1]));
		if (!find(cfg, "\"rope_type\"\\s*:\\s*\"([a-z]+)\"").equals("linear"))
			throw new IllegalArgumentException(args[1] + ": rope_type is not linear");
		float theta = Float.parseFloat(find(cfg, "\"rope_theta\"\\s*:\\s*([0-9.eE+-]+)"));
		float factor = Float.parseFloat(find(cfg, "\"factor\"\\s*:\\s*([0-9.eE+-]+)"));

		try (FileChannel src = FileChannel.open(in, StandardOpenOption.READ)) {
			ByteBuffer b = src.map(FileChannel.MapMode.READ_ONLY, 0, Math.min(src.size(), 64L << 20))
					.order(ByteOrder.LITTLE_ENDIAN);
			if (b.getInt() != 0x46554747)
				throw new IOException(in + ": not a GGUF file");
			int version = b.getInt();
			long tensors = b.getLong(), kvs = b.getLong();
			ByteArrayOutputStream keys = new ByteArrayOutputStream();
			String arch = null;
			long alignment = 32;
			int written = 0;
			boolean typeSeen = false;
			for (long i = 0; i < kvs; i++) {
				int start = b.position();
				String key = string(b);
				int type = b.getInt();
				int valueAt = b.position();
				skip(b, type);
				if (key.equals("general.architecture")) {
					b.position(valueAt);
					arch = string(b);
				}
				if (key.equals("general.alignment"))
					alignment = b.getInt(valueAt);
				if (arch != null && key.equals(arch + ".rope.freq_base")) {
					if (type != F32)
						throw new IOException(key + " is not f32");
					keys.write(kv(key, F32, f32(theta)));
				} else if (arch != null && key.equals(arch + ".rope.scaling.type")) {
					keys.write(kv(key, STRING, str("linear")));
					typeSeen = true;
				} else if (arch != null && key.equals(arch + ".rope.scaling.factor")) {
					throw new IOException(key + " is already present: nothing to fix");
				} else {
					byte[] raw = new byte[b.position() - start];
					b.get(start, raw);
					keys.write(raw);
				}
				written++;
			}
			if (arch == null)
				throw new IOException(in + ": general.architecture must come before the rope keys");
			if (!typeSeen) {
				keys.write(kv(arch + ".rope.scaling.type", STRING, str("linear")));
				written++;
			}
			keys.write(kv(arch + ".rope.scaling.factor", F32, f32(factor)));
			written++;
			int infoStart = b.position();
			for (long t = 0; t < tensors; t++) {
				string(b);
				int dims = b.getInt();
				b.position(b.position() + 8 * dims + 4 + 8);
			}
			byte[] infos = new byte[b.position() - infoStart];
			b.get(infoStart, infos);
			long dataStart = align(b.position(), alignment);

			ByteBuffer head = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
			head.putInt(0x46554747).putInt(version).putLong(tensors).putLong(written).flip();
			long headerLen = 24 + keys.size() + infos.length;
			ByteBuffer pad = ByteBuffer.allocate((int) (align(headerLen, alignment) - headerLen));
			try (FileChannel dst = FileChannel.open(out, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
				dst.write(head);
				dst.write(ByteBuffer.wrap(keys.toByteArray()));
				dst.write(ByteBuffer.wrap(infos));
				dst.write(pad);
				long pos = dataStart, end = src.size();
				while (pos < end)
					pos += src.transferTo(pos, end - pos, dst);
			}
			System.out.printf("%s: %s.rope.freq_base %s, rope.scaling linear factor %s%n", out, arch, theta, factor);
		}
		MessageDigest sha = MessageDigest.getInstance("SHA-256");
		try (FileChannel f = FileChannel.open(out, StandardOpenOption.READ)) {
			ByteBuffer buf = ByteBuffer.allocate(1 << 20);
			while (f.read(buf.clear()) > 0)
				sha.update(buf.flip());
		}
		System.out.printf("bytes %d%nsha256 %s%n", Files.size(out), HexFormat.of().formatHex(sha.digest()));
	}

	private static String find(String json, String regex) {
		Matcher m = Pattern.compile(regex).matcher(json);
		if (!m.find())
			throw new IllegalArgumentException("config.json: no match for " + regex);
		return m.group(1);
	}

	private static long align(long x, long a) {
		return (x + a - 1) / a * a;
	}

	private static String string(ByteBuffer b) {
		byte[] s = new byte[(int) b.getLong()];
		b.get(s);
		return new String(s, StandardCharsets.UTF_8);
	}

	private static void skip(ByteBuffer b, int type) {
		switch (type) {
		case 0, 1, 7 -> b.position(b.position() + 1);
		case 2, 3 -> b.position(b.position() + 2);
		case U32, 5, F32 -> b.position(b.position() + 4);
		case 10, 11, 12 -> b.position(b.position() + 8);
		case STRING -> b.position(b.position() + (int) b.getLong());
		case ARRAY -> {
			int t = b.getInt();
			long n = b.getLong();
			for (long i = 0; i < n; i++)
				skip(b, t);
		}
		default -> throw new IllegalStateException("unknown GGUF value type " + type);
		}
	}

	private static byte[] kv(String key, int type, byte[] value) {
		byte[] k = str(key);
		ByteBuffer o = ByteBuffer.allocate(k.length + 4 + value.length).order(ByteOrder.LITTLE_ENDIAN);
		return o.put(k).putInt(type).put(value).array();
	}

	private static byte[] str(String s) {
		byte[] u = s.getBytes(StandardCharsets.UTF_8);
		return ByteBuffer.allocate(8 + u.length).order(ByteOrder.LITTLE_ENDIAN).putLong(u.length).put(u).array();
	}

	private static byte[] f32(float f) {
		return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(f).array();
	}
}
