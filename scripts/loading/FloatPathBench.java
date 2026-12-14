import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.Arrays;
import java.util.Random;

/**
 * Median ms per call of three weight-reading CPU paths (integer decode, float-activation matvec, LoRA transposed
 * matvec) on a Q4_K and a Q6_K 2048 x 2048 matrix, run against a Juno jar on the class path through reflection.
 * Argument {@code native}: the weights in a read-only native segment (a jar with segment weights only).
 * Prints one JSON line per path.
 */
public class FloatPathBench {
	public static void main(String[] args) throws Throwable {
		boolean nativeSeg = args.length > 0 && args[0].equals("native");
		Class<?> qt = Class.forName("cab.ml.juno.node.GgufReader$QuantizedTensor");
		Class<?> support = Class.forName("cab.ml.juno.node.CpuIntegerKernelsTestSupport");
		Method synth = support.getDeclaredMethod("synthetic", int.class, int.class, int.class, Random.class);
		synth.setAccessible(true);
		Class<?> llama = Class.forName("cab.ml.juno.node.LlamaTransformerHandler");
		Method floatMv = llama.getDeclaredMethod("matVecFloatActivation", qt, float[].class, int.class, int.class, int.class);
		floatMv.setAccessible(true);
		Class<?> ik = Class.forName("cab.ml.juno.node.CpuIntegerKernels");
		Method intMv = ik.getDeclaredMethod("matVecInto", qt, float[].class, int.class, int.class, float[].class, int.class, boolean.class);
		intMv.setAccessible(true);
		Class<?> lora = Class.forName("cab.ml.juno.node.LoraTrainableHandler");
		Method trMv = lora.getDeclaredMethod("transposedMatVec", qt, float[].class, int.class, int.class);
		trMv.setAccessible(true);
		int n = 2048;
		Random rnd = new Random(7);
		float[] x = new float[n];
		for (int i = 0; i < n; i++) x[i] = (float) rnd.nextGaussian();
		float[] y = new float[n];
		for (int type : new int[] { 12, 14 }) {
			Object t = synth.invoke(null, type, n, n, rnd);
			if (nativeSeg) {
				Method data = qt.getMethod("data");
				MemorySegment heap = (MemorySegment) data.invoke(t);
				MemorySegment seg = Arena.ofAuto().allocate(heap.byteSize(), 64);
				seg.copyFrom(heap);
				Constructor<?> c = qt.getConstructor(String.class, int.class, long.class, MemorySegment.class);
				t = c.newInstance("w", type, (long) n * n, seg.asReadOnly());
			}
			final Object w = t;
			report("type " + type + " integer decode", () -> intMv.invoke(null, w, x, 0, n, y, n, false));
			report("type " + type + " float activation", () -> floatMv.invoke(null, w, x, 0, n, n));
			report("type " + type + " lora transposed", () -> trMv.invoke(null, w, x, n, n));
		}
	}

	interface Call { void run() throws Throwable; }

	static void report(String name, Call c) throws Throwable {
		for (int i = 0; i < 60; i++) c.run();
		long[] t = new long[40];
		for (int i = 0; i < t.length; i++) {
			long s = System.nanoTime();
			c.run();
			t[i] = System.nanoTime() - s;
		}
		double[] ms = new double[t.length];
		for (int i = 0; i < t.length; i++) ms[i] = t[i] / 1e6;
		double[] s = ms.clone();
		Arrays.sort(s);
		System.out.printf(java.util.Locale.ROOT, "{\"bench\":\"float-path\",\"variant\":\"%s\",\"ms\":%s,\"median_ms\":%.4f}%n",
				name, Arrays.toString(ms), s[s.length / 2]);
	}
}
