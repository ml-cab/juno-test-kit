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
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A minimal reader of a model's original {@code model.safetensors} for the float64 oracles (maintainer tool), so an
 * oracle can stand on the published weights instead of a converted GGUF: an 8-byte little-endian header length, a JSON
 * header of {@code name: {dtype, shape, data_offsets}}, then the data. F16, BF16 and F32 tensors, widened exactly to
 * double. Files up to 2 GiB (one mapping).
 */
final class SafeTensors64 implements AutoCloseable {

	private record Entry(String dtype, long[] shape, long begin, long end) {
	}

	private static final Pattern ENTRY = Pattern.compile("\"([^\"]+)\"\\s*:\\s*\\{([^{}]*)\\}");
	private static final Pattern DTYPE = Pattern.compile("\"dtype\"\\s*:\\s*\"([A-Z0-9]+)\"");
	private static final Pattern SHAPE = Pattern.compile("\"shape\"\\s*:\\s*\\[([0-9,\\s]*)\\]");
	private static final Pattern OFFSETS = Pattern.compile("\"data_offsets\"\\s*:\\s*\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]");

	private final FileChannel ch;
	private final java.nio.ByteBuffer data;
	private final Map<String, Entry> entries = new HashMap<>();

	SafeTensors64(Path file) throws IOException {
		this.ch = FileChannel.open(file, StandardOpenOption.READ);
		MappedByteBuffer all = ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size());
		all.order(ByteOrder.LITTLE_ENDIAN);
		long n = all.getLong(0);
		byte[] h = new byte[(int) n];
		all.get(8, h);
		Matcher m = ENTRY.matcher(new String(h, StandardCharsets.UTF_8));
		while (m.find()) {
			if (m.group(1).equals("__metadata__"))
				continue;
			Matcher d = DTYPE.matcher(m.group(2)), s = SHAPE.matcher(m.group(2)), o = OFFSETS.matcher(m.group(2));
			if (!d.find() || !s.find() || !o.find())
				throw new IOException(file + ": unreadable header entry " + m.group(1));
			String dims = s.group(1).trim();
			long[] shape = dims.isEmpty() ? new long[0]
					: java.util.Arrays.stream(dims.split(",")).map(String::trim).mapToLong(Long::parseLong).toArray();
			entries.put(m.group(1), new Entry(d.group(1), shape, Long.parseLong(o.group(1)), Long.parseLong(o.group(2))));
		}
		this.data = all.slice(8 + (int) n, (int) (ch.size() - 8 - n)).order(ByteOrder.LITTLE_ENDIAN);
	}

	boolean has(String name) {
		return entries.containsKey(name);
	}

	long[] shape(String name) {
		return entry(name).shape();
	}

	/** Every element of a tensor, row-major, widened to double. */
	double[] all(String name) {
		Entry e = entry(name);
		int width = switch (e.dtype()) {
		case "F16", "BF16" -> 2;
		case "F32" -> 4;
		default -> throw new IllegalArgumentException(name + ": dtype " + e.dtype() + " not read by this oracle");
		};
		int count = (int) ((e.end() - e.begin()) / width);
		double[] out = new double[count];
		int base = (int) e.begin();
		for (int i = 0; i < count; i++) {
			int at = base + i * width;
			out[i] = switch (e.dtype()) {
			case "F16" -> Float.float16ToFloat(data.getShort(at));
			case "BF16" -> Float.intBitsToFloat((data.getShort(at) & 0xFFFF) << 16);
			default -> data.getFloat(at);
			};
		}
		return out;
	}

	/** Rows {@code ids} of a two-dimensional tensor, concatenated, widened to double (a token table without decoding it whole). */
	double[] rows(String name, int[] ids) {
		Entry e = entry(name);
		if (e.shape().length != 2 || !List.of("F16", "BF16", "F32").contains(e.dtype()))
			throw new IllegalArgumentException(name + ": rows need a two-dimensional F16, BF16 or F32 tensor");
		int cols = (int) e.shape()[1], width = e.dtype().equals("F32") ? 4 : 2;
		boolean bf16 = e.dtype().equals("BF16");
		double[] out = new double[ids.length * cols];
		for (int r = 0; r < ids.length; r++) {
			int at = (int) e.begin() + ids[r] * cols * width;
			for (int c = 0; c < cols; c++)
				out[r * cols + c] = width == 4 ? data.getFloat(at + c * 4)
						: bf16 ? Float.intBitsToFloat((data.getShort(at + c * 2) & 0xFFFF) << 16)
						: Float.float16ToFloat(data.getShort(at + c * 2));
		}
		return out;
	}

	private Entry entry(String name) {
		Entry e = entries.get(name);
		if (e == null)
			throw new IllegalArgumentException("tensor not in the file: " + name);
		return e;
	}

	@Override
	public void close() throws IOException {
		ch.close();
	}
}
