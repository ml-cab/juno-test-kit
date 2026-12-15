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
 * A float64 BERT cross-encoder (the ms-marco-MiniLM rerankers) for the reranker oracle (maintainer tool), on the
 * published weights ({@code model.safetensors}, {@link SafeTensors64}) as transformers' BertForSequenceClassification
 * computes it: word + position + token-type embedding (type 0 up to and including the first {@code [SEP]}, 1 after),
 * LayerNorm; per layer, post-norm: Q/K/V with bias, softmax({@code q.k / sqrt(d)}), output dense, residual LayerNorm;
 * intermediate dense, exact GELU, output dense, residual LayerNorm. Score: {@code classifier(tanh(pooler(x[0])))}.
 */
final class BertPair64 {

	private final java.util.function.Function<String, double[]> all;
	private final java.util.function.BiFunction<String, int[], double[]> rows;
	private final java.util.function.Predicate<String> has;
	private final int layers, width, heads, headDim, sep;
	private final double eps = 1e-12;

	BertPair64(SafeTensors64 w, int heads, int sep) {
		this(w::all, w::rows, w::has, (int) w.shape("bert.embeddings.word_embeddings.weight")[1], heads, sep);
	}

	/**
	 * On a GGUF's weights (exactly, {@link Gguf64}; the converter's names), the pooler from the published weights the
	 * GGUF lacks: only arithmetic differs from Juno, which reads the same two sources.
	 */
	BertPair64(Gguf64 g, SafeTensors64 pooler, int heads, int sep) {
		this(n -> n.startsWith("bert.pooler.") ? pooler.all(n) : g.all(ggufName(n)), (n, ids) -> g.rows(ggufName(n), ids),
				n -> n.startsWith("bert.pooler.") ? pooler.has(n) : g.has(ggufName(n)),
				(int) g.tensor("token_embd.weight").dims()[0], heads, sep);
	}

	private BertPair64(java.util.function.Function<String, double[]> all,
			java.util.function.BiFunction<String, int[], double[]> rows, java.util.function.Predicate<String> has, int width,
			int heads, int sep) {
		this.all = all;
		this.rows = rows;
		this.has = has;
		this.width = width;
		int l = 0;
		while (has.test("bert.encoder.layer." + l + ".attention.self.query.weight"))
			l++;
		this.layers = l;
		this.heads = heads;
		this.headDim = width / heads;
		this.sep = sep;
	}

	/** The published tensor name -> the GGUF converter's name (same row-major layout). */
	static String ggufName(String n) {
		String[][] map = { { "bert.embeddings.word_embeddings.", "token_embd." },
				{ "bert.embeddings.position_embeddings.", "position_embd." },
				{ "bert.embeddings.token_type_embeddings.", "token_types." }, { "bert.embeddings.LayerNorm.", "token_embd_norm." },
				{ "bert.encoder.layer.", "blk." }, { "attention.self.query.", "attn_q." }, { "attention.self.key.", "attn_k." },
				{ "attention.self.value.", "attn_v." }, { "attention.output.dense.", "attn_output." },
				{ "attention.output.LayerNorm.", "attn_output_norm." }, { "intermediate.dense.", "ffn_up." },
				{ "output.dense.", "ffn_down." }, { "output.LayerNorm.", "layer_output_norm." },
				{ "classifier.", "cls.output." } };
		for (String[] m : map)
			n = n.replace(m[0], m[1]);
		return n;
	}

	double[] scores(List<int[]> seqs) {
		double[] types = all.apply("bert.embeddings.token_type_embeddings.weight");
		List<double[][]> xs = new ArrayList<>();
		for (int[] ids : seqs) {
			double[] emb = rows.apply("bert.embeddings.word_embeddings.weight", ids);
			int[] pos = IntStream.range(0, ids.length).toArray();
			double[] pe = rows.apply("bert.embeddings.position_embeddings.weight", pos);
			double[][] x = new double[ids.length][width];
			int type = 0;
			for (int i = 0; i < ids.length; i++) {
				for (int c = 0; c < width; c++)
					x[i][c] = emb[i * width + c] + pe[i * width + c] + types[type * width + c];
				if (type == 0 && ids[i] == sep)
					type = 1;
			}
			xs.add(ln(x, "bert.embeddings.LayerNorm"));
		}
		for (int l = 0; l < layers; l++) {
			String p = "bert.encoder.layer." + l + ".";
			double[] wq = all.apply(p + "attention.self.query.weight"), bq = all.apply(p + "attention.self.query.bias"),
					wk = all.apply(p + "attention.self.key.weight"), bk = all.apply(p + "attention.self.key.bias"),
					wv = all.apply(p + "attention.self.value.weight"), bv = all.apply(p + "attention.self.value.bias"),
					wo = all.apply(p + "attention.output.dense.weight"), bo = all.apply(p + "attention.output.dense.bias"),
					wi = all.apply(p + "intermediate.dense.weight"), bi = all.apply(p + "intermediate.dense.bias"),
					wd = all.apply(p + "output.dense.weight"), bd = all.apply(p + "output.dense.bias");
			int ff = bi.length;
			for (int s = 0; s < xs.size(); s++) {
				double[][] x = xs.get(s);
				double[][] a = attend(lin(x, wq, bq, width), lin(x, wk, bk, width), lin(x, wv, bv, width));
				x = ln(add(x, lin(a, wo, bo, width)), p + "attention.output.LayerNorm");
				double[][] h = lin(x, wi, bi, ff);
				for (double[] row : h)
					for (int c = 0; c < ff; c++)
						row[c] = Gte64.gelu(row[c]);
				xs.set(s, ln(add(x, lin(h, wd, bd, width)), p + "output.LayerNorm"));
			}
		}
		double[] pw = all.apply("bert.pooler.dense.weight"), pb = all.apply("bert.pooler.dense.bias"),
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
					double pr = sc[j] / sum;
					for (int d = 0; d < headDim; d++)
						out[i][o + d] += pr * v[j][o + d];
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

	/** {@code x W^T + b}: W row-major {@code [out][in]} (a torch Linear). */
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
