import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A minimal GGUF reader for the maintainer oracles, independent of Juno's: metadata, tensor directory, and exact
 * dequantization to double of the tensor types the encoder files use (F32, F16, Q8_0). Anything else is refused.
 * GGUF dims are innermost first, so a [in, out] weight is out rows of in values, row-major.
 */
final class Gguf64 implements AutoCloseable {

	record Tensor(String name, long[] dims, int type, long offset) {
		long elements() {
			long n = 1;
			for (long d : dims)
				n *= d;
			return n;
		}

		int rowLength() {
			return (int) dims[0];
		}
	}

	private static final ValueLayout.OfLong U64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfInt U32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfShort U16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfFloat F32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
	private static final ValueLayout.OfDouble F64 = ValueLayout.JAVA_DOUBLE_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

	private final Arena arena = Arena.ofShared();
	private final MemorySegment file;
	private final Map<String, Object> meta = new LinkedHashMap<>();
	private final Map<String, Tensor> tensors = new LinkedHashMap<>();
	private long pos;
	private long dataStart;

	Gguf64(Path path) throws IOException {
		try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
			file = ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size(), arena);
		}
		if (file.get(U32, 0) != 0x46554747)
			throw new IOException(path + ": not a GGUF file");
		pos = 8;
		long nTensors = u64(), nKv = u64();
		for (long i = 0; i < nKv; i++) {
			String k = str();
			meta.put(k, value(u32()));
		}
		List<Tensor> list = new ArrayList<>();
		for (long i = 0; i < nTensors; i++) {
			String name = str();
			int nd = u32();
			long[] dims = new long[nd];
			for (int d = 0; d < nd; d++)
				dims[d] = u64();
			list.add(new Tensor(name, dims, u32(), u64()));
		}
		long align = meta.containsKey("general.alignment") ? ((Number) meta.get("general.alignment")).longValue() : 32;
		dataStart = (pos + align - 1) / align * align;
		for (Tensor t : list)
			tensors.put(t.name(), t);
	}

	Object meta(String key) {
		if (!meta.containsKey(key))
			throw new IllegalArgumentException("no metadata " + key);
		return meta.get(key);
	}

	boolean hasMeta(String key) {
		return meta.containsKey(key);
	}

	boolean has(String name) {
		return tensors.containsKey(name);
	}

	Tensor tensor(String name) {
		Tensor t = tensors.get(name);
		if (t == null)
			throw new IllegalArgumentException("no tensor " + name);
		return t;
	}

	Iterable<String> names() {
		return tensors.keySet();
	}

	/** The whole tensor, exactly, as doubles in file order. */
	double[] all(String name) {
		Tensor t = tensor(name);
		double[] out = new double[Math.toIntExact(t.elements())];
		rows(t, 0, Math.toIntExact(t.elements() / t.rowLength()), out);
		return out;
	}

	/** Selected rows (each of the tensor's innermost length), exactly, as doubles, concatenated. */
	double[] rows(String name, int[] rows) {
		Tensor t = tensor(name);
		int len = t.rowLength();
		double[] out = new double[rows.length * len];
		double[] one = new double[len];
		for (int i = 0; i < rows.length; i++) {
			rows(t, rows[i], 1, one);
			System.arraycopy(one, 0, out, i * len, len);
		}
		return out;
	}

	private void rows(Tensor t, int first, int count, double[] out) {
		int len = t.rowLength();
		long base = dataStart + t.offset();
		switch (t.type()) {
		case 0 -> {
			for (long i = 0, e = (long) first * len; i < (long) count * len; i++, e++)
				out[(int) i] = file.get(F32, base + e * 4);
		}
		case 1 -> {
			for (long i = 0, e = (long) first * len; i < (long) count * len; i++, e++)
				out[(int) i] = Float.float16ToFloat(file.get(U16, base + e * 2));
		}
		case 8 -> {
			if (len % 32 != 0)
				throw new IllegalArgumentException(t.name() + ": Q8_0 row of " + len);
			long blocksPerRow = len / 32;
			int o = 0;
			for (long r = first; r < first + count; r++)
				for (long b = 0; b < blocksPerRow; b++) {
					long at = base + (r * blocksPerRow + b) * 34;
					double scale = Float.float16ToFloat(file.get(U16, at));
					for (int j = 0; j < 32; j++)
						out[o++] = scale * file.get(ValueLayout.JAVA_BYTE, at + 2 + j);
				}
		}
		default -> throw new IllegalArgumentException(t.name() + ": tensor type " + t.type()
				+ " is not one the oracle dequantizes (F32, F16, Q8_0)");
		}
	}

	private long u64() {
		long v = file.get(U64, pos);
		pos += 8;
		return v;
	}

	private int u32() {
		int v = file.get(U32, pos);
		pos += 4;
		return v;
	}

	private String str() {
		int n = Math.toIntExact(u64());
		byte[] b = file.asSlice(pos, n).toArray(ValueLayout.JAVA_BYTE);
		pos += n;
		return new String(b, StandardCharsets.UTF_8);
	}

	private Object value(int type) {
		switch (type) {
		case 0, 1 -> {
			byte b = file.get(ValueLayout.JAVA_BYTE, pos);
			pos += 1;
			return type == 0 ? (long) (b & 0xff) : (long) b;
		}
		case 2, 3 -> {
			short s = file.get(U16, pos);
			pos += 2;
			return type == 2 ? (long) (s & 0xffff) : (long) s;
		}
		case 4, 5 -> {
			int v = u32();
			return type == 4 ? Integer.toUnsignedLong(v) : (long) v;
		}
		case 6 -> {
			float f = file.get(F32, pos);
			pos += 4;
			return (double) f;
		}
		case 7 -> {
			byte b = file.get(ValueLayout.JAVA_BYTE, pos);
			pos += 1;
			return b != 0;
		}
		case 8 -> {
			return str();
		}
		case 9 -> {
			int et = u32();
			long n = u64();
			List<Object> l = new ArrayList<>((int) Math.min(n, 1 << 20));
			for (long i = 0; i < n; i++)
				l.add(value(et));
			return l;
		}
		case 10, 11 -> {
			return u64();
		}
		case 12 -> {
			double d = file.get(F64, pos);
			pos += 8;
			return d;
		}
		default -> throw new IllegalArgumentException("GGUF value type " + type);
		}
	}

	@Override
	public void close() {
		arena.close();
	}

}
