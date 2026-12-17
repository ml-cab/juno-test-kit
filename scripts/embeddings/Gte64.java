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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.IntStream;

/**
 * A float64 GTE reranker ({@code gte-multilingual-reranker-base}, the {@code new} architecture) for the reranker oracle
 * (maintainer tool), standing on the published weights ({@code model.safetensors}, read by {@link SafeTensors64}) and
 * the published configuration ({@code config.json}), not on a converted GGUF, and written from the model's own
 * modeling code (owner decision, 2026-12-14). Per sequence: word plus token-type-0 embedding, LayerNorm; per layer,
 * post-norm: packed Q/K/V with bias, split-half RoPE (inverse frequencies {@code theta^(-2j/d) / factor}, the
 * published NTK scaling written as {@code rope_type} linear), bidirectional attention scaled by {@code 1/sqrt(d)},
 * output projection, residual, LayerNorm; {@code up_gate} split as up then gate, {@code down(gelu(gate) * up)} with
 * the exact (erf) GELU, residual, LayerNorm. The score: {@code classifier(tanh(pooler(x_0)))}.
 */
final class Gte64 {

	private final java.util.function.Function<String, double[]> all;
	private final java.util.function.BiFunction<String, int[], double[]> rows;
	private final int layers, width, heads, headDim;
	private final double eps;
	private final double[] invFreq;

	Gte64(SafeTensors64 w, Path config) throws IOException {
		this(w::all, w::rows, config);
	}

	/**
	 * On a GGUF's weights (dequantized exactly, {@link Gguf64}) with the published configuration's RoPE, whatever the
	 * file's rope keys say: the same weights Juno multiplies, so only arithmetic differs.
	 */
	Gte64(Gguf64 g, Path config) throws IOException {
		this(n -> g.all(ggufName(n)), (n, ids) -> g.rows(ggufName(n), ids), config);
	}

	private Gte64(java.util.function.Function<String, double[]> all,
			java.util.function.BiFunction<String, int[], double[]> rows, Path config) throws IOException {
		this.all = all;
		this.rows = rows;
		String c = Files.readString(config);
		this.layers = (int) num(c, "num_hidden_layers");
		this.width = (int) num(c, "hidden_size");
		this.heads = (int) num(c, "num_attention_heads");
		this.headDim = width / heads;
		this.eps = num(c, "layer_norm_eps");
		Matcher type = Pattern.compile("\"rope_type\"\\s*:\\s*\"([a-z]+)\"").matcher(c);
		if (!type.find() || !type.group(1).equals("linear"))
			throw new IllegalArgumentException(config + ": this oracle reads rope_type linear (the published NTK scaling)");
		double theta = num(c, "rope_theta"), factor = num(c, "factor");
		this.invFreq = new double[headDim / 2];
		for (int j = 0; j < invFreq.length; j++)
			invFreq[j] = Math.pow(theta, -2.0 * j / headDim) / factor;
	}

	/** The published tensor name -> the GGUF converter's name (same row-major layout). */
	static String ggufName(String n) {
		String[][] map = { { "new.embeddings.word_embeddings.", "token_embd." },
				{ "new.embeddings.token_type_embeddings.", "token_types." },
				{ "new.embeddings.LayerNorm.", "token_embd_norm." }, { "attention.qkv_proj.", "attn_qkv." },
				{ "attention.o_proj.", "attn_output." }, { "mlp.up_gate_proj.", "ffn_up." },
				{ "mlp.down_proj.", "ffn_down." }, { "attn_ln.", "attn_output_norm." },
				{ "mlp_ln.", "layer_output_norm." }, { "new.pooler.dense.", "cls." }, { "classifier.", "cls.output." },
				{ "new.encoder.layer.", "blk." } };
		for (String[] m : map)
			n = n.replace(m[0], m[1]);
		return n;
	}

	private static double num(String json, String key) {
		Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*(-?[0-9.eE+-]+)").matcher(json);
		if (!m.find())
			throw new IllegalArgumentException("config.json has no " + key);
		return Double.parseDouble(m.group(1));
	}

	/** The relevance score of every sequence (token ids as the engine fed them). */
	double[] scores(List<int[]> seqs) {
		double[] tt = all.apply("new.embeddings.token_type_embeddings.weight");
		List<double[][]> xs = new ArrayList<>();
		for (int[] ids : seqs) {
			double[] emb = rows.apply("new.embeddings.word_embeddings.weight", ids);
			double[][] x = new double[ids.length][width];
			for (int i = 0; i < ids.length; i++)
				for (int c = 0; c < width; c++)
					x[i][c] = emb[i * width + c] + tt[c];
			xs.add(ln(x, "new.embeddings.LayerNorm"));
		}
		for (int l = 0; l < layers; l++) {
			String p = "new.encoder.layer." + l + ".";
			double[] wqkv = all.apply(p + "attention.qkv_proj.weight"), bqkv = all.apply(p + "attention.qkv_proj.bias"),
					wo = all.apply(p + "attention.o_proj.weight"), bo = all.apply(p + "attention.o_proj.bias"),
					wug = all.apply(p + "mlp.up_gate_proj.weight"), wd = all.apply(p + "mlp.down_proj.weight"),
					bd = all.apply(p + "mlp.down_proj.bias");
			int ff = wug.length / width / 2;
			for (int s = 0; s < xs.size(); s++) {
				double[][] x = xs.get(s);
				int n = x.length;
				double[][] qkv = lin(x, wqkv, bqkv, 3 * width);
				double[][] q = new double[n][width], k = new double[n][width], v = new double[n][width];
				for (int i = 0; i < n; i++) {
					System.arraycopy(qkv[i], 0, q[i], 0, width);
					System.arraycopy(qkv[i], width, k[i], 0, width);
					System.arraycopy(qkv[i], 2 * width, v[i], 0, width);
				}
				rope(q);
				rope(k);
				double[][] o = lin(attend(q, k, v), wo, bo, width);
				x = ln(add(x, o), p + "attn_ln");
				double[][] ug = lin(x, wug, null, 2 * ff);
				double[][] h = new double[n][ff];
				for (int i = 0; i < n; i++)
					for (int c = 0; c < ff; c++)
						h[i][c] = gelu(ug[i][ff + c]) * ug[i][c];
				xs.set(s, ln(add(x, lin(h, wd, bd, width)), p + "mlp_ln"));
			}
			System.err.print("   layer " + (l + 1) + "/" + layers + "\r");
		}
		System.err.print("                    \r");
		double[] pw = all.apply("new.pooler.dense.weight"), pb = all.apply("new.pooler.dense.bias"),
				cw = all.apply("classifier.weight"), cb = all.apply("classifier.bias");
		double[] out = new double[xs.size()];
		for (int s = 0; s < out.length; s++) {
			double[] pooled = lin(new double[][] { xs.get(s)[0] }, pw, pb, width)[0];
			double sc = cb[0];
			for (int c = 0; c < width; c++)
				sc += cw[c] * Math.tanh(pooled[c]);
			out[s] = sc;
		}
		return out;
	}

	/** Exact GELU, {@code z/2 (1 + erf(z/sqrt 2))}. */
	static double gelu(double z) {
		return 0.5 * z * (1 + erf(z / Math.sqrt(2)));
	}

	/**
	 * erf by the all-positive series {@code 2x/sqrt(pi) e^(-x^2) sum (2x^2)^n / (1*3*...*(2n+1))} (no cancellation,
	 * about 1e-16 relative); |x| >= 6 is +-1 to double precision.
	 */
	static double erf(double x) {
		double a = Math.abs(x);
		if (a >= 6)
			return Math.signum(x);
		double t = 2 * a * a, term = 1, sum = 1;
		for (int n = 1; term > 1e-17 * sum; n++) {
			term *= t / (2 * n + 1);
			sum += term;
		}
		return Math.signum(x) * 2 * a / Math.sqrt(Math.PI) * Math.exp(-a * a) * sum;
	}

	/** Split-half rotation of every head at positions 0..n-1. */
	private void rope(double[][] x) {
		int half = headDim / 2;
		for (int t = 0; t < x.length; t++)
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				for (int j = 0; j < half; j++) {
					double ang = t * invFreq[j], c = Math.cos(ang), s = Math.sin(ang);
					double a = x[t][o + j], b = x[t][o + half + j];
					x[t][o + j] = a * c - b * s;
					x[t][o + half + j] = b * c + a * s;
				}
			}
	}

	private double[][] attend(double[][] q, double[][] k, double[][] v) {
		int n = q.length;
		double[][] out = new double[n][width];
		double scale = 1 / Math.sqrt(headDim);
		IntStream.range(0, n).parallel().forEach(i -> {
			double[] sc = new double[n];
			for (int h = 0; h < heads; h++) {
				int o = h * headDim;
				double max = Double.NEGATIVE_INFINITY;
				for (int j = 0; j < n; j++) {
					double s = 0;
					for (int d = 0; d < headDim; d++)
						s += q[i][o + d] * k[j][o + d];
					sc[j] = s * scale;
					max = Math.max(max, sc[j]);
				}
				double sum = 0;
				for (int j = 0; j < n; j++)
					sum += (sc[j] = Math.exp(sc[j] - max));
				for (int j = 0; j < n; j++) {
					double p = sc[j] / sum;
					for (int d = 0; d < headDim; d++)
						out[i][o + d] += p * v[j][o + d];
				}
			}
		});
		return out;
	}

	private double[][] ln(double[][] x, String base) {
		double[] g = all.apply(base + ".weight"), b = all.apply(base + ".bias");
		double[][] out = new double[x.length][width];
		for (int i = 0; i < x.length; i++) {
			double mean = 0, var = 0;
			for (double v : x[i])
				mean += v;
			mean /= width;
			for (double v : x[i])
				var += (v - mean) * (v - mean);
			double inv = 1 / Math.sqrt(var / width + eps);
			for (int c = 0; c < width; c++)
				out[i][c] = (x[i][c] - mean) * inv * g[c] + b[c];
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

	/** {@code x W^T + b}: W row-major {@code [out][in]} (a torch Linear), b may be null. */
	private static double[][] lin(double[][] x, double[] wt, double[] b, int outs) {
		int in = x[0].length;
		double[][] y = new double[x.length][outs];
		IntStream.range(0, x.length).parallel().forEach(i -> {
			double[] xi = x[i], yi = y[i];
			for (int o = 0; o < outs; o++) {
				double s = b == null ? 0 : b[o];
				int base = o * in;
				for (int c = 0; c < in; c++)
					s += wt[base + c] * xi[c];
				yi[o] = s;
			}
		});
		return y;
	}
}
