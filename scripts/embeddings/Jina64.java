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
 * A float64 JinaBERT v1 reranker (jina-reranker-v1-tiny-en, -turbo-en) for the reranker oracle (maintainer tool), on
 * the published weights ({@code model.safetensors}, {@link SafeTensors64}) and written from the published
 * {@code modeling_bert.py} (JinaBertForSequenceClassification): word + token-type-0 embedding, LayerNorm (no position
 * embeddings); per layer, post-norm: Q/K/V with bias, scores {@code q.k / sqrt(d) - slope_h |i - j|} (the published
 * slopes, the extra heads halved), softmax, output dense, residual LayerNorm; GLU MLP {@code gated_layers} split as
 * gated then non-gated, {@code wo(gelu(gated) * non_gated)} with the exact GELU, residual LayerNorm. Score:
 * {@code classifier(tanh(pooler(x[0])))}.
 */
final class Jina64 {

	private final SafeTensors64 w;
	private final int layers, width, heads, headDim;
	private final double eps = 1e-12;
	private final double[] slopes;

	Jina64(SafeTensors64 w, java.nio.file.Path config) throws java.io.IOException {
		this.w = w;
		java.util.regex.Matcher m = java.util.regex.Pattern.compile("\"num_attention_heads\"\\s*:\\s*(\\d+)")
				.matcher(java.nio.file.Files.readString(config));
		if (!m.find())
			throw new IllegalArgumentException(config + " has no num_attention_heads");
		this.width = (int) w.shape("bert.embeddings.word_embeddings.weight")[1];
		int l = 0;
		while (w.has("bert.encoder.layer." + l + ".attention.self.query.weight"))
			l++;
		this.layers = l;
		this.heads = Integer.parseInt(m.group(1));
		this.headDim = width / heads;
		this.slopes = slopes(heads);
	}

	/** The published {@code _get_alibi_head_slopes}. */
	static double[] slopes(int n) {
		if (Integer.bitCount(n) == 1) {
			double start = Math.pow(2, -Math.pow(2, -(Math.log(n) / Math.log(2) - 3)));
			double[] s = new double[n];
			for (int i = 0; i < n; i++)
				s[i] = start * Math.pow(start, i);
			return s;
		}
		int p = Integer.highestOneBit(n);
		double[] a = slopes(p), b = slopes(2 * p), out = new double[n];
		System.arraycopy(a, 0, out, 0, p);
		for (int i = 0; i < n - p; i++)
			out[p + i] = b[2 * i] / 2;
		return out;
	}

	double[] scores(List<int[]> seqs) {
		double[] tt = w.rows("bert.embeddings.token_type_embeddings.weight", new int[] { 0 });
		List<double[][]> xs = new ArrayList<>();
		for (int[] ids : seqs) {
			double[] emb = w.rows("bert.embeddings.word_embeddings.weight", ids);
			double[][] x = new double[ids.length][width];
			for (int i = 0; i < ids.length; i++)
				for (int c = 0; c < width; c++)
					x[i][c] = emb[i * width + c] + tt[c];
			xs.add(ln(x, "bert.embeddings.LayerNorm"));
		}
		for (int l = 0; l < layers; l++) {
			String p = "bert.encoder.layer." + l + ".";
			double[] wq = w.all(p + "attention.self.query.weight"), bq = w.all(p + "attention.self.query.bias"),
					wk = w.all(p + "attention.self.key.weight"), bk = w.all(p + "attention.self.key.bias"),
					wv = w.all(p + "attention.self.value.weight"), bv = w.all(p + "attention.self.value.bias"),
					wo = w.all(p + "attention.output.dense.weight"), bo = w.all(p + "attention.output.dense.bias"),
					wg = w.all(p + "mlp.gated_layers.weight"), wd = w.all(p + "mlp.wo.weight"), bd = w.all(p + "mlp.wo.bias");
			int ff = wg.length / width / 2;
			for (int s = 0; s < xs.size(); s++) {
				double[][] x = xs.get(s);
				int n = x.length;
				double[][] a = attend(lin(x, wq, bq, width), lin(x, wk, bk, width), lin(x, wv, bv, width));
				x = ln(add(x, lin(a, wo, bo, width)), p + "attention.output.LayerNorm");
				double[][] gl = lin(x, wg, null, 2 * ff);
				double[][] h = new double[n][ff];
				for (int i = 0; i < n; i++)
					for (int c = 0; c < ff; c++)
						h[i][c] = Gte64.gelu(gl[i][c]) * gl[i][ff + c];
				xs.set(s, ln(add(x, lin(h, wd, bd, width)), p + "mlp.layernorm"));
			}
		}
		double[] pw = w.all("bert.pooler.dense.weight"), pb = w.all("bert.pooler.dense.bias"),
				cw = w.all("classifier.weight"), cb = w.all("classifier.bias");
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
					sc[j] = s * scale - slopes[h] * Math.abs(i - j);
					max = Math.max(max, sc[j]);
				}
				double sum = 0;
				for (int j = 0; j < n; j++)
					sum += (sc[j] = Math.exp(sc[j] - max));
				for (int j = 0; j < n; j++) {
					double pr = sc[j] / sum;
					for (int d = 0; d < headDim; d++)
						out[i][o + d] += pr * v[j][o + d];
				}
			}
		});
		return out;
	}

	private double[][] ln(double[][] x, String base) {
		double[] g = w.all(base + ".weight"), b = w.all(base + ".bias");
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
