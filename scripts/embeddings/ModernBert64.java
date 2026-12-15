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

import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

/**
 * A float64 ModernBERT reranker ({@code modern-bert}: gte-reranker-modernbert-base) for the reranker oracle
 * (maintainer tool), on a GGUF's weights read exactly by {@link Gguf64}, written from the published ModernBERT
 * modeling code and the model's config (classifier_pooling mean, gelu = exact erf GELU everywhere, no biases, no norm
 * biases): embedding LayerNorm; per layer, pre-norm (layer 0 without), packed Q/K/V, split-half RoPE (global layers,
 * every {@code sliding_window_pattern}-th from layer 0, base {@code rope.freq_base}; local layers base
 * {@code rope.freq_base_swa} and attention within {@code |i - j| <= sliding_window / 2}), output projection,
 * residual; {@code Wi} split as input then gate, {@code Wo(gelu(input) * gate)}, residual; final LayerNorm. Score:
 * {@code cls.output(LayerNorm(gelu(cls(mean x))))} + bias.
 */
final class ModernBert64 {

	private final Gguf64 g;
	private final int layers, width, heads, headDim, ff, half, pattern;
	private final double eps, globalBase, localBase;

	ModernBert64(Gguf64 g) {
		this.g = g;
		String p = "modern-bert.";
		this.layers = num(p + "block_count");
		this.width = num(p + "embedding_length");
		this.heads = num(p + "attention.head_count");
		this.ff = num(p + "feed_forward_length");
		this.headDim = width / heads;
		this.half = num(p + "attention.sliding_window") / 2;
		this.pattern = num(p + "attention.sliding_window_pattern");
		this.eps = ((Number) g.meta(p + "attention.layer_norm_epsilon")).doubleValue();
		this.globalBase = ((Number) g.meta(p + "rope.freq_base")).doubleValue();
		this.localBase = ((Number) g.meta(p + "rope.freq_base_swa")).doubleValue();
	}

	private int num(String key) {
		return ((Number) g.meta(key)).intValue();
	}

	/** The relevance score of every sequence (token ids as the engine fed them). */
	double[] scores(List<int[]> seqs) {
		List<double[][]> xs = new ArrayList<>();
		for (int[] ids : seqs) {
			double[] emb = g.rows("token_embd.weight", ids);
			double[][] x = new double[ids.length][width];
			for (int i = 0; i < ids.length; i++)
				System.arraycopy(emb, i * width, x[i], 0, width);
			xs.add(ln(x, "token_embd_norm"));
		}
		for (int l = 0; l < layers; l++) {
			String p = "blk." + l + ".";
			double[] wqkv = g.all(p + "attn_qkv.weight"), wo = g.all(p + "attn_output.weight"),
					wi = g.all(p + "ffn_up.weight"), wd = g.all(p + "ffn_down.weight");
			boolean global = l % pattern == 0;
			for (int s = 0; s < xs.size(); s++) {
				double[][] x = xs.get(s);
				int n = x.length;
				double[][] in = g.has(p + "attn_norm.weight") ? ln(x, p + "attn_norm") : x;
				double[][] qkv = lin(in, wqkv, 3 * width);
				double[][] q = new double[n][width], k = new double[n][width], v = new double[n][width];
				for (int i = 0; i < n; i++) {
					System.arraycopy(qkv[i], 0, q[i], 0, width);
					System.arraycopy(qkv[i], width, k[i], 0, width);
					System.arraycopy(qkv[i], 2 * width, v[i], 0, width);
				}
				double base = global ? globalBase : localBase;
				rope(q, base);
				rope(k, base);
				x = add(x, lin(attend(q, k, v, global ? Integer.MAX_VALUE : half), wo, width));
				double[][] ug = lin(ln(x, p + "ffn_norm"), wi, 2 * ff);
				double[][] h = new double[n][ff];
				for (int i = 0; i < n; i++)
					for (int c = 0; c < ff; c++)
						h[i][c] = Gte64.gelu(ug[i][c]) * ug[i][ff + c];
				xs.set(s, add(x, lin(h, wd, width)));
			}
			System.err.print("   layer " + (l + 1) + "/" + layers + "\r");
		}
		System.err.print("                    \r");
		double[] cw = g.all("cls.weight"), ow = g.all("cls.output.weight"), ob = g.all("cls.output.bias");
		double[] out = new double[xs.size()];
		for (int s = 0; s < out.length; s++) {
			double[][] x = ln(xs.get(s), "output_norm");
			double[] mean = new double[width];
			for (double[] row : x)
				for (int c = 0; c < width; c++)
					mean[c] += row[c] / x.length;
			double[][] c = lin(new double[][] { mean }, cw, width);
			for (int i = 0; i < width; i++)
				c[0][i] = Gte64.gelu(c[0][i]);
			double[] z = ln(c, "cls.norm")[0];
			double sc = ob[0];
			for (int i = 0; i < width; i++)
				sc += ow[i] * z[i];
			out[s] = sc;
		}
		return out;
	}

	private void rope(double[][] x, double base) {
		int hh = headDim / 2;
		for (int t = 0; t < x.length; t++)
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				for (int j = 0; j < hh; j++) {
					double ang = t * Math.pow(base, -2.0 * j / headDim), c = Math.cos(ang), s = Math.sin(ang);
					double a = x[t][o + j], b = x[t][o + hh + j];
					x[t][o + j] = a * c - b * s;
					x[t][o + hh + j] = b * c + a * s;
				}
			}
	}

	/** Attention of row i over rows j with |i - j| <= window (all rows when window is MAX_VALUE). */
	private double[][] attend(double[][] q, double[][] k, double[][] v, int window) {
		int n = q.length;
		double[][] out = new double[n][width];
		double scale = 1 / Math.sqrt(headDim);
		IntStream.range(0, n).parallel().forEach(i -> {
			int a = window == Integer.MAX_VALUE ? 0 : Math.max(0, i - window);
			int b = window == Integer.MAX_VALUE ? n : Math.min(n, i + window + 1);
			double[] sc = new double[b - a];
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				double max = Double.NEGATIVE_INFINITY;
				for (int j = a; j < b; j++) {
					double s = 0;
					for (int d = 0; d < headDim; d++)
						s += q[i][o + d] * k[j][o + d];
					sc[j - a] = s * scale;
					max = Math.max(max, sc[j - a]);
				}
				double sum = 0;
				for (int j = 0; j < sc.length; j++)
					sum += (sc[j] = Math.exp(sc[j] - max));
				for (int j = a; j < b; j++) {
					double p = sc[j - a] / sum;
					for (int d = 0; d < headDim; d++)
						out[i][o + d] += p * v[j][o + d];
				}
			}
		});
		return out;
	}

	/** LayerNorm with weight only (the model has no norm biases). */
	private double[][] ln(double[][] x, String base) {
		double[] w = g.all(base + ".weight");
		int m = w.length;
		double[][] out = new double[x.length][m];
		for (int i = 0; i < x.length; i++) {
			double mean = 0, var = 0;
			for (double v : x[i])
				mean += v;
			mean /= m;
			for (double v : x[i])
				var += (v - mean) * (v - mean);
			double inv = 1 / Math.sqrt(var / m + eps);
			for (int c = 0; c < m; c++)
				out[i][c] = (x[i][c] - mean) * inv * w[c];
		}
		return out;
	}

	private static double[][] add(double[][] a, double[][] b) {
		double[][] out = new double[a.length][];
		for (int i = 0; i < a.length; i++) {
			out[i] = a[i].clone();
			for (int c = 0; c < out[i].length; c++)
				out[i][c] += b[i][c];
		}
		return out;
	}

	/** {@code x W^T}: W row-major {@code [out][in]} (GGUF order, innermost = in). */
	private static double[][] lin(double[][] x, double[] wt, int outs) {
		int in = x[0].length;
		double[][] y = new double[x.length][outs];
		IntStream.range(0, x.length).parallel().forEach(i -> {
			double[] xi = x[i], yi = y[i];
			for (int o = 0; o < outs; o++) {
				double s = 0;
				int base = o * in;
				for (int c = 0; c < in; c++)
					s += wt[base + c] * xi[c];
				yi[o] = s;
			}
		});
		return y;
	}
}
