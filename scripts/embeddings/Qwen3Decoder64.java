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

import java.util.List;
import java.util.stream.IntStream;

/**
 * A float64 Qwen3 decoder for the reranker oracle (maintainer tool), independent of Juno: weights dequantized exactly
 * by {@link Gguf64}, activations never rounded. Per layer: RMSNorm, Q/K/V projections, per-head RMSNorm of Q and K,
 * split-half (NEOX) RoPE at positions 0..n-1, causal grouped-query attention, output projection, residual; RMSNorm,
 * SwiGLU feed-forward ({@code down(silu(gate) * up)}), residual. The score of a sequence is
 * {@code (yes - no) . RMSNorm(x_last)} with the rows of {@code cls.output.weight} the file labels yes and no: the
 * log-odds of "yes". Runs layer-major over all sequences, so one layer's weights are held at a time; rows in parallel.
 */
final class Qwen3Decoder64 {

	private final Gguf64 g;
	private final int layers, width, heads, kvHeads, headDim;
	private final double eps, theta;

	Qwen3Decoder64(Gguf64 g) {
		this.g = g;
		String p = "qwen3.";
		this.layers = num(p + "block_count").intValue();
		this.width = num(p + "embedding_length").intValue();
		this.heads = num(p + "attention.head_count").intValue();
		this.kvHeads = num(p + "attention.head_count_kv").intValue();
		this.headDim = g.hasMeta(p + "attention.key_length") ? num(p + "attention.key_length").intValue() : width / heads;
		this.eps = num(p + "attention.layer_norm_rms_epsilon").doubleValue();
		this.theta = num(p + "rope.freq_base").doubleValue();
	}

	private Number num(String key) {
		return (Number) g.meta(key);
	}

	/** The yes-minus-no log-odds of every sequence (token ids as the engine fed them). */
	double[] scores(List<int[]> seqs) {
		double[][][] xs = new double[seqs.size()][][];
		for (int s = 0; s < xs.length; s++) {
			int[] ids = seqs.get(s);
			double[] emb = g.rows("token_embd.weight", ids);
			xs[s] = new double[ids.length][width];
			for (int i = 0; i < ids.length; i++)
				System.arraycopy(emb, i * width, xs[s][i], 0, width);
		}
		for (int l = 0; l < layers; l++) {
			String p = "blk." + l + ".";
			double[] an = g.all(p + "attn_norm.weight"), qn = g.all(p + "attn_q_norm.weight"),
					kn = g.all(p + "attn_k_norm.weight"), wq = g.all(p + "attn_q.weight"), wk = g.all(p + "attn_k.weight"),
					wv = g.all(p + "attn_v.weight"), wo = g.all(p + "attn_output.weight"), fn = g.all(p + "ffn_norm.weight"),
					wg = g.all(p + "ffn_gate.weight"), wu = g.all(p + "ffn_up.weight"), wd = g.all(p + "ffn_down.weight");
			int qw = heads * headDim, kw = kvHeads * headDim, ff = wg.length / width;
			for (int s = 0; s < xs.length; s++) {
				double[][] x = xs[s];
				int n = x.length;
				double[][] a = rms(x, an);
				double[][] q = lin(a, wq, qw), k = lin(a, wk, kw), v = lin(a, wv, kw);
				headNorm(q, qn, heads);
				headNorm(k, kn, kvHeads);
				rope(q, heads);
				rope(k, kvHeads);
				double[][] att = attend(q, k, v, n);
				double[][] o = lin(att, wo, width);
				for (int i = 0; i < n; i++)
					for (int c = 0; c < width; c++)
						x[i][c] += o[i][c];
				double[][] f = rms(x, fn);
				double[][] gate = lin(f, wg, ff), up = lin(f, wu, ff);
				IntStream.range(0, n).parallel().forEach(i -> {
					for (int c = 0; c < ff; c++) {
						double z = gate[i][c];
						gate[i][c] = z / (1 + Math.exp(-z)) * up[i][c];
					}
				});
				double[][] d = lin(gate, wd, width);
				for (int i = 0; i < n; i++)
					for (int c = 0; c < width; c++)
						x[i][c] += d[i][c];
			}
			System.err.print("   layer " + (l + 1) + "/" + layers + "\r");
		}
		double[] on = g.all("output_norm.weight"), head = g.all("cls.output.weight");
		List<?> labels = (List<?>) g.meta("qwen3.classifier.output_labels");
		int yes = labels.indexOf("yes"), no = labels.indexOf("no");
		if (yes < 0 || no < 0)
			throw new IllegalArgumentException("qwen3.classifier.output_labels must name yes and no");
		double[] out = new double[xs.length];
		for (int s = 0; s < xs.length; s++) {
			double[][] last = rms(new double[][] { xs[s][xs[s].length - 1] }, on);
			double sc = 0;
			for (int c = 0; c < width; c++)
				sc += (head[yes * width + c] - head[no * width + c]) * last[0][c];
			out[s] = sc;
		}
		return out;
	}

	private double[][] rms(double[][] x, double[] w) {
		double[][] out = new double[x.length][];
		for (int i = 0; i < x.length; i++) {
			double ss = 0;
			for (double v : x[i])
				ss += v * v;
			double inv = 1 / Math.sqrt(ss / x[i].length + eps);
			out[i] = new double[x[i].length];
			for (int c = 0; c < x[i].length; c++)
				out[i][c] = x[i][c] * inv * w[c];
		}
		return out;
	}

	/** {@code x W^T}: W row-major {@code [out][in]}, in = x's width. */
	private static double[][] lin(double[][] x, double[] w, int outs) {
		int in = x[0].length;
		double[][] y = new double[x.length][outs];
		IntStream.range(0, x.length).parallel().forEach(i -> {
			double[] xi = x[i], yi = y[i];
			for (int o = 0; o < outs; o++) {
				double s = 0;
				int b = o * in;
				for (int c = 0; c < in; c++)
					s += w[b + c] * xi[c];
				yi[o] = s;
			}
		});
		return y;
	}

	/** RMSNorm of each head's slice with the shared per-head weight. */
	private void headNorm(double[][] x, double[] w, int nHeads) {
		for (double[] row : x)
			for (int h = 0; h < nHeads; h++) {
				int o = h * headDim;
				double ss = 0;
				for (int d = 0; d < headDim; d++)
					ss += row[o + d] * row[o + d];
				double inv = 1 / Math.sqrt(ss / headDim + eps);
				for (int d = 0; d < headDim; d++)
					row[o + d] = row[o + d] * inv * w[d];
			}
	}

	/** Split-half rotation per head: pair (d, d + headDim/2), angle pos * theta^(-2d/headDim). */
	private void rope(double[][] x, int nHeads) {
		int half = headDim / 2;
		for (int pos = 0; pos < x.length; pos++)
			for (int h = 0; h < nHeads; h++) {
				int o = h * headDim;
				for (int d = 0; d < half; d++) {
					double ang = pos * Math.pow(theta, -2.0 * d / headDim);
					double c = Math.cos(ang), s = Math.sin(ang), a = x[pos][o + d], b = x[pos][o + d + half];
					x[pos][o + d] = a * c - b * s;
					x[pos][o + d + half] = a * s + b * c;
				}
			}
	}

	/** Causal attention, query head h reading key/value head h / (heads / kvHeads). */
	private double[][] attend(double[][] q, double[][] k, double[][] v, int n) {
		double[][] out = new double[n][heads * headDim];
		int group = heads / kvHeads;
		double scale = 1 / Math.sqrt(headDim);
		IntStream.range(0, n).parallel().forEach(i -> {
			double[] sc = new double[i + 1];
			for (int h = 0; h < heads; h++) {
				int qo = h * headDim, ko = (h / group) * headDim;
				double max = Double.NEGATIVE_INFINITY;
				for (int j = 0; j <= i; j++) {
					double s = 0;
					for (int d = 0; d < headDim; d++)
						s += q[i][qo + d] * k[j][ko + d];
					sc[j] = s * scale;
					max = Math.max(max, sc[j]);
				}
				double sum = 0;
				for (int j = 0; j <= i; j++)
					sum += (sc[j] = Math.exp(sc[j] - max));
				for (int j = 0; j <= i; j++) {
					double wgt = sc[j] / sum;
					for (int d = 0; d < headDim; d++)
						out[i][qo + d] += wgt * v[j][ko + d];
				}
			}
		});
		return out;
	}
}
