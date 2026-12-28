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
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.ShortBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Copies a GGUF with every F16 tensor rewritten as BF16, each weight rounded to the nearest, ties to even. The two
 * types take the same room, so no offset moves and everything else is copied as it is.
 */
final class Bf16Copy {

	private static final int F16 = 1;
	private static final int BF16 = 30;
	/** {@code general.file_type} of a mostly-BF16 file. */
	private static final int FILE_TYPE_BF16 = 32;
	private static final long HEADER_LIMIT = 256L << 20;
	private static final int CHUNK = 1 << 20;

	private final ByteBuffer header;

	private Bf16Copy(ByteBuffer header) {
		this.header = header;
	}

	private record Tensor(long offset, int weights) {
	}

	/** Writes {@code out} from {@code in} and returns the number of tensors rewritten. */
	static int write(Path in, Path out) throws IOException {
		Files.copy(in, out);
		try (FileChannel c = FileChannel.open(out, StandardOpenOption.READ, StandardOpenOption.WRITE)) {
			ByteBuffer h = c.map(FileChannel.MapMode.READ_WRITE, 0, Math.min(c.size(), HEADER_LIMIT))
					.order(ByteOrder.LITTLE_ENDIAN);
			List<Tensor> tensors = new Bf16Copy(h).retype();
			for (Tensor t : tensors)
				convert(c.map(FileChannel.MapMode.READ_WRITE, t.offset(), t.weights() * 2L)
						.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer());
			return tensors.size();
		}
	}

	/** Marks the F16 tensors BF16 in the header and returns where their weights are in the file. */
	private List<Tensor> retype() {
		header.position(8);
		long tensorCount = header.getLong();
		long keyCount = header.getLong();
		int align = 32;
		for (long i = 0; i < keyCount; i++) {
			String key = string();
			int type = header.getInt();
			int at = header.position();
			skipValue(type);
			if (key.equals("general.alignment"))
				align = header.getInt(at);
			else if (key.equals("general.file_type"))
				header.putInt(at, FILE_TYPE_BF16);
		}
		List<Tensor> found = new ArrayList<>();
		for (long i = 0; i < tensorCount; i++) {
			string();
			long weights = 1;
			for (int d = header.getInt(); d > 0; d--)
				weights *= header.getLong();
			int typeAt = header.position();
			int type = header.getInt();
			long offset = header.getLong();
			if (type == F16) {
				header.putInt(typeAt, BF16);
				found.add(new Tensor(offset, Math.toIntExact(weights)));
			}
		}
		long base = (header.position() + align - 1L) / align * align;
		return found.stream().map(t -> new Tensor(base + t.offset(), t.weights())).toList();
	}

	private static void convert(ShortBuffer s) {
		int n = s.capacity();
		IntStream.range(0, (n + CHUNK - 1) / CHUNK).parallel().forEach(chunk -> {
			int end = (int) Math.min(n, (chunk + 1L) * CHUNK);
			for (int i = chunk * CHUNK; i < end; i++)
				s.put(i, fromFloat(Float.float16ToFloat(s.get(i))));
		});
	}

	static short fromFloat(float f) {
		int bits = Float.floatToRawIntBits(f);
		return (short) ((bits + 0x7FFF + (bits >>> 16 & 1)) >>> 16);
	}

	private String string() {
		byte[] b = new byte[Math.toIntExact(header.getLong())];
		header.get(b);
		return new String(b, StandardCharsets.UTF_8);
	}

	private void skipValue(int type) {
		switch (type) {
		case 0, 1, 7 -> header.get();
		case 2, 3 -> header.getShort();
		case 4, 5, 6 -> header.getInt();
		case 10, 11, 12 -> header.getLong();
		case 8 -> string();
		case 9 -> {
			int element = header.getInt();
			long n = header.getLong();
			for (long i = 0; i < n; i++)
				skipValue(element);
		}
		default -> throw new IllegalArgumentException("GGUF metadata type " + type);
		}
	}
}
