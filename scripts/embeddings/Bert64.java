import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

/**
 * An independent float64 implementation of the encoders Juno serves, read from the same GGUF file: weights
 * dequantized exactly ({@link Gguf64}), activations never rounded. The correctness oracle for Juno's encoders and
 * rerank head. Families: {@code bert} (absolute positions, separate Q/K/V or fused attn_qkv, GELU in tanh form;
 * also the XLM-RoBERTa rerankers, whose files hold the position table without RoBERTa's two padding rows) and
 * {@code nomic-bert} (no position table, fused Q|K|V, split-half rotary positions on Q and K, SwiGLU).
 * Post-norm blocks. Sequences run layer-major, so one layer's weights are dequantized at a time.
 */
final class Bert64 {

	final Gguf64 g;
	final String arch;
	final int layers, width, heads;
	final double eps, ropeBase;

	/** {@code -Dgelu=exact}: the exact (erf) GELU of the published BERT models, as Juno's {@code --encoderGelu exact}. */
	static final boolean EXACT_GELU = "exact".equals(System.getProperty("gelu"));

	Bert64(Gguf64 g) {
		this.g = g;
		this.arch = (String) g.meta("general.architecture");
		if (!arch.equals("bert") && !arch.equals("nomic-bert"))
			throw new IllegalArgumentException("architecture " + arch + "; this oracle covers bert and nomic-bert");
		String p = arch + ".";
		layers = num(p + "block_count").intValue();
		width = num(p + "embedding_length").intValue();
		heads = num(p + "attention.head_count").intValue();
		eps = num(p + "attention.layer_norm_epsilon").doubleValue();
		ropeBase = arch.equals("nomic-bert") ? num(p + "rope.freq_base").doubleValue() : 0;
	}

	Number num(String key) {
		return (Number) g.meta(key);
	}

	/** 1 mean, 2 cls (the file's pooling type); absent on a reranker. */
	String pooling() {
		int t = num(arch + ".pooling_type").intValue();
		return switch (t) {
		case 1 -> "mean";
		case 2 -> "cls";
		default -> throw new IllegalArgumentException("pooling type " + t);
		};
	}

	/** Hidden states [tokens][width] of every sequence, after the last layer. */
	List<double[][]> encode(List<int[]> seqs) {
		int h = width;
		double[] typ = g.all("token_types.weight");
		double[] pos = arch.equals("bert") ? g.all("position_embd.weight") : null;
		Map<String, double[]> norm = Map.of("token_embd_norm.weight", g.all("token_embd_norm.weight"),
				"token_embd_norm.bias", g.all("token_embd_norm.bias"));
		List<double[][]> xs = new ArrayList<>();
		for (int[] ids : seqs) {
			double[] emb = g.rows("token_embd.weight", ids);
			double[][] x = new double[ids.length][h];
			for (int t = 0; t < ids.length; t++)
				for (int i = 0; i < h; i++)
					x[t][i] = emb[t * h + i] + typ[i] + (pos == null ? 0 : pos[t * h + i]);
			xs.add(ln(x, norm, "token_embd_norm"));
		}
		for (int l = 0; l < layers; l++) {
			String p = "blk." + l + ".";
			Map<String, double[]> w = new HashMap<>();
			for (String n : g.names())
				if (n.startsWith(p))
					w.put(n, g.all(n));
			for (int s = 0; s < xs.size(); s++) {
				double[][] x = xs.get(s);
				double[][] q, k, v;
				if (w.containsKey(p + "attn_qkv.weight")) {
					double[][] qkv = lin(x, w, p + "attn_qkv");
					q = cols(qkv, 0, h);
					k = cols(qkv, h, h);
					v = cols(qkv, 2 * h, h);
					if (arch.equals("nomic-bert")) {
						q = rope(q);
						k = rope(k);
					}
				} else {
					q = lin(x, w, p + "attn_q");
					k = lin(x, w, p + "attn_k");
					v = lin(x, w, p + "attn_v");
				}
				x = ln(add(x, lin(attend(q, k, v), w, p + "attn_output")), w, p + "attn_output_norm");
				double[][] u;
				if (arch.equals("bert")) {
					u = lin(x, w, p + "ffn_up");
					for (double[] r : u)
						for (int i = 0; i < r.length; i++) {
							double a = r[i];
							r[i] = EXACT_GELU ? Gte64.gelu(a) // --encoderGelu exact: the published activation
									: 0.5 * a * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (a + 0.044715 * a * a * a)));
						}
				} else {
					double[][] gate = lin(x, w, p + "ffn_gate");
					u = lin(x, w, p + "ffn_up");
					for (int t = 0; t < u.length; t++)
						for (int i = 0; i < u[t].length; i++)
							u[t][i] *= gate[t][i] / (1 + Math.exp(-gate[t][i]));
				}
				xs.set(s, ln(add(x, lin(u, w, p + "ffn_down")), w, p + "layer_output_norm"));
			}
			System.err.print("   layer " + (l + 1) + "/" + layers + "\r");
		}
		System.err.print("                    \r");
		return xs;
	}

	/** The pooled vector (raw, not normalized) of an embedding model. */
	static double[] pool(double[][] x, String pooling) {
		if (pooling.equals("cls"))
			return x[0].clone();
		double[] m = new double[x[0].length];
		for (double[] r : x)
			for (int i = 0; i < m.length; i++)
				m[i] += r[i];
		for (int i = 0; i < m.length; i++)
			m[i] /= x.length;
		return m;
	}

	/** A reranker's score: {@code cls.output . tanh(cls . x[0] + cls.bias) + cls.output.bias} (dense optional). */
	double score(double[][] x) {
		double[] c = x[0];
		if (g.has("cls.weight")) {
			Map<String, double[]> w = Map.of("cls.weight", g.all("cls.weight"), "cls.bias", g.all("cls.bias"));
			c = lin(new double[][] { c }, w, "cls")[0];
			for (int i = 0; i < c.length; i++)
				c[i] = Math.tanh(c[i]);
		}
		double[] o = g.all("cls.output.weight");
		double s = g.all("cls.output.bias")[0];
		for (int i = 0; i < width; i++)
			s += o[i] * c[i];
		return s;
	}

	private static double[][] lin(double[][] x, Map<String, double[]> w, String base) {
		double[] m = w.get(base + ".weight");
		double[] b = w.get(base + ".bias");
		int in = x[0].length, out = m.length / in;
		double[][] y = new double[x.length][out];
		IntStream.range(0, x.length * out).parallel().forEach(e -> {
			int t = e / out, o = e % out;
			double s = 0;
			double[] r = x[t];
			int at = o * in;
			for (int i = 0; i < in; i++)
				s += r[i] * m[at + i];
			y[t][o] = b == null ? s : s + b[o];
		});
		return y;
	}

	private double[][] ln(double[][] x, Map<String, double[]> w, String base) {
		double[] gam = w.get(base + ".weight"), bet = w.get(base + ".bias");
		double[][] y = new double[x.length][];
		for (int t = 0; t < x.length; t++) {
			double[] r = x[t];
			double mean = 0, var = 0;
			for (double a : r)
				mean += a;
			mean /= r.length;
			for (double a : r)
				var += (a - mean) * (a - mean);
			var /= r.length;
			double inv = 1 / Math.sqrt(var + eps);
			y[t] = new double[r.length];
			for (int i = 0; i < r.length; i++)
				y[t][i] = (r[i] - mean) * inv * gam[i] + bet[i];
		}
		return y;
	}

	private double[][] attend(double[][] q, double[][] k, double[][] v) {
		int n = q.length, hd = width / heads;
		double[][] out = new double[n][width];
		double scale = 1 / Math.sqrt(hd);
		IntStream.range(0, heads * n).parallel().forEach(e -> {
			int h = e / n, t = e % n, o = h * hd;
			double[] s = new double[n];
			double max = Double.NEGATIVE_INFINITY;
			for (int j = 0; j < n; j++) {
				double d = 0;
				for (int i = 0; i < hd; i++)
					d += q[t][o + i] * k[j][o + i];
				s[j] = d * scale;
				max = Math.max(max, s[j]);
			}
			double sum = 0;
			for (int j = 0; j < n; j++) {
				s[j] = Math.exp(s[j] - max);
				sum += s[j];
			}
			for (int j = 0; j < n; j++) {
				double p = s[j] / sum;
				for (int i = 0; i < hd; i++)
					out[t][o + i] += p * v[j][o + i];
			}
		});
		return out;
	}

	/** Split-half (NEOX) rotation of every head: pair (i, i + hd/2), angle pos * base^(-2i/hd). */
	private double[][] rope(double[][] x) {
		int hd = width / heads, half = hd / 2;
		double[][] out = new double[x.length][];
		for (int t = 0; t < x.length; t++) {
			out[t] = x[t].clone();
			for (int h = 0; h < heads; h++) {
				int o = h * hd;
				for (int i = 0; i < half; i++) {
					double ang = t * Math.pow(ropeBase, -2.0 * i / hd);
					double c = Math.cos(ang), s = Math.sin(ang), a = x[t][o + i], b = x[t][o + half + i];
					out[t][o + i] = a * c - b * s;
					out[t][o + half + i] = a * s + b * c;
				}
			}
		}
		return out;
	}

	private static double[][] cols(double[][] x, int from, int n) {
		double[][] y = new double[x.length][];
		for (int t = 0; t < x.length; t++)
			y[t] = java.util.Arrays.copyOfRange(x[t], from, from + n);
		return y;
	}

	private static double[][] add(double[][] a, double[][] b) {
		double[][] y = new double[a.length][];
		for (int t = 0; t < a.length; t++) {
			y[t] = new double[a[t].length];
			for (int i = 0; i < a[t].length; i++)
				y[t][i] = a[t][i] + b[t][i];
		}
		return y;
	}
}
