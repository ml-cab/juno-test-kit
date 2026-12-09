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
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

/**
 * A dedicated embedding model served by {@code juno local --api-port}: the model list names it an embedding
 * model, {@code /v1/embeddings} returns one unit-length vector per input that matches a float64 oracle of the
 * same file (cosine at least 0.998 per text on the default integer kernels), related texts score above
 * unrelated ones, the raw opt-out, the over-context and {@code dimensions} answers, and the routes that generate
 * text answer HTTP 400. With {@code refusals=true} also the CLI: the embed console, and cluster, LoRA training
 * and merge refusing the file in one {@code ERROR:} line with exit status 1.
 *
 * <p>Args: {@code model} (the file), {@code modelId} (its entry in the kit's list, which names the oracle
 * resource {@code embeddings/<modelId>.tsv}), {@code dimensions} (a size the model publishes, or absent),
 * {@code refusals}, {@code serverHeap}, {@code logDir}.
 */
final class EmbeddingProbe implements KitProbe {

	static final double MIN_COSINE = 0.998;
	private static final Duration START = Duration.ofMinutes(5);
	private static final Duration ONCE = Duration.ofMinutes(5);

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		String modelId = args.getOrDefault("modelId", "");
		String heap = args.getOrDefault("serverHeap", "1g");
		Path work = Path.of(args.getOrDefault("logDir", ".")).resolve(id);
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		Map<String, String[]> oracle = oracle(modelId);

		try (JunoProcess s = JunoProcess.serve(work.resolve("server"), heap,
				List.of("--model-path", model.toAbsolutePath().toString(), "--local", "--cpu"), START)) {
			JsonNode m = s.get("/v1/models").json().path("data").path(0);
			int width = m.path("x_juno_dimensions").asInt(-1);
			int context = m.path("x_juno_context_length").asInt(-1);
			facts.put("servedId", m.path("id").asText());
			facts.put("dimensions", width);
			facts.put("contextLength", context);
			checks.add(new ProbeReport.Check("/v1/models names the model an embedding model",
					"embedding".equals(m.path("x_juno_capability").asText()), m.toString()));

			List<String> ids = new ArrayList<>(oracle.keySet());
			List<String> texts = ids.stream().map(t -> oracle.get(t)[0]).toList();
			if (texts.isEmpty())
				texts = List.of("Hello, world!", "What is the capital of France?",
						"Paris is the capital and most populous city of France.");
			JunoProcess.Answer a = s.post("/v1/embeddings", body(texts).toString());
			List<float[]> got = vectors(a);
			boolean shape = a.status() == 200 && got.size() == texts.size()
					&& got.stream().allMatch(v -> v.length == width && Math.abs(norm(v) - 1) < 1e-4);
			checks.add(new ProbeReport.Check("/v1/embeddings: one unit-length vector of the model's width per input",
					shape, a.status() + ", " + got.size() + " vectors of " + (got.isEmpty() ? 0 : got.get(0).length)));

			if (oracle.isEmpty()) {
				checks.add(new ProbeReport.Check("vectors match the float64 oracle (cosine >= " + MIN_COSINE + ")", false,
						"no oracle for model id '" + modelId + "'"));
			} else if (shape) {
				double min = 1;
				String worst = "";
				for (int i = 0; i < ids.size(); i++) {
					double c = cosine(got.get(i), parse(oracle.get(ids.get(i))[1]));
					if (c < min) {
						min = c;
						worst = ids.get(i);
					}
				}
				facts.put("minOracleCosine", min);
				checks.add(new ProbeReport.Check("vectors match the float64 oracle (cosine >= " + MIN_COSINE + ")",
						min >= MIN_COSINE, String.format(Locale.ROOT, "min %.6f at %s", min, worst)));
				int q = ids.indexOf("c03"), ans = ids.indexOf("c04"), cjk = ids.indexOf("c09");
				if (q >= 0 && ans >= 0 && cjk >= 0) {
					double related = dot(got.get(q), got.get(ans)), unrelated = dot(got.get(q), got.get(cjk));
					checks.add(new ProbeReport.Check("a question scores its answer above an unrelated text",
							related > unrelated,
							String.format(Locale.ROOT, "%.4f related, %.4f unrelated", related, unrelated)));
				}
			}

			a = s.post("/v1/embeddings", body(List.of(texts.get(0))).put("x_juno_normalize", false).toString());
			List<float[]> raw = vectors(a);
			checks.add(new ProbeReport.Check("x_juno_normalize false returns the raw vector",
					a.status() == 200 && raw.size() == 1 && Math.abs(norm(raw.get(0)) - 1) > 1e-3,
					a.status() + (raw.isEmpty() ? "" : String.format(Locale.ROOT, ", norm %.4f", norm(raw.get(0))))));

			a = s.post("/v1/embeddings", body(List.of("word ".repeat(Math.max(context, 1) + 8))).toString());
			checks.add(new ProbeReport.Check("an input over the context is HTTP 400 naming the limit",
					a.status() == 400 && a.body().contains("context_length_exceeded")
							&& a.body().contains(String.valueOf(context)),
					a.status() + " " + clip(a.body())));

			String dims = args.get("dimensions");
			if (dims != null) {
				int d = Integer.parseInt(dims);
				a = s.post("/v1/embeddings", body(List.of(texts.get(0))).put("dimensions", d).toString());
				List<float[]> cut = vectors(a);
				checks.add(new ProbeReport.Check("dimensions " + d + ": " + d + " values at unit length",
						a.status() == 200 && cut.size() == 1 && cut.get(0).length == d && Math.abs(norm(cut.get(0)) - 1) < 1e-4,
						a.status() + (cut.isEmpty() ? "" : ", " + cut.get(0).length + " values")));
			}
			a = s.post("/v1/embeddings", body(List.of(texts.get(0))).put("dimensions", 7).toString());
			checks.add(new ProbeReport.Check("a size the model does not publish is HTTP 400 naming dimensions",
					a.status() == 400 && a.body().contains("\"dimensions\""), a.status() + " " + clip(a.body())));

			JunoProcess.Answer chat = s.post("/v1/chat/completions",
					"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
			JunoProcess.Answer infer = s.post("/v1/inference", "{\"prompt\":\"hi\"}");
			checks.add(new ProbeReport.Check("chat completions and /v1/inference are HTTP 400 naming the model",
					chat.status() == 400 && chat.body().contains("model_is_embedding_only") && infer.status() == 400
							&& infer.body().contains("MODEL_IS_EMBEDDING_ONLY"),
					"chat " + chat.status() + ", inference " + infer.status()));
		}

		if (Boolean.parseBoolean(args.getOrDefault("refusals", "false")))
			refusals(model, heap, work, checks);
		boolean passed = checks.stream().allMatch(ProbeReport.Check::passed);
		return new ProbeReport(id, ProbeKind.CHECK, passed, checks, List.of(), facts);
	}

	private static void refusals(Path model, String heap, Path work, List<ProbeReport.Check> checks) throws Exception {
		String path = model.toAbsolutePath().toString();
		JunoProcess.Result r = JunoProcess.runOnce(work.resolve("console"), heap,
				List.of("--model-path", path, "--local", "--cpu"), "Hello, world!\nexit\n", ONCE);
		checks.add(new ProbeReport.Check("the embed console answers with token count and dimensions",
				r.exit() == 0 && r.output().contains("embed> ") && r.output().contains("tokens "), tail(r.output())));
		for (String mode : new String[] { "cluster", "lora" }) {
			List<String> a = new ArrayList<>(List.of("--model-path", path, "--cpu"));
			if (mode.equals("lora"))
				a.add("--lora");
			r = JunoProcess.runOnce(work.resolve(mode), heap, a, "", ONCE);
			checks.add(refusal(mode, r));
		}
		r = JunoProcess.runOnceMain(work.resolve("merge"), heap, "cab.ml.juno.player.LoraMergeMain",
				List.of("--model-path", path, "--lora-path", work.resolve("none.lora").toString()), ONCE);
		checks.add(refusal("merge", r));
	}

	private static ProbeReport.Check refusal(String mode, JunoProcess.Result r) {
		boolean ok = r.exit() == 1 && r.output().lines().anyMatch(l -> l.startsWith("ERROR: ") && l.contains("embedding model"));
		return new ProbeReport.Check(mode + " refuses the file in one ERROR: line, exit status 1", ok,
				"exit " + r.exit() + ", " + tail(r.output()));
	}

	/** {@code text id -> {text, oracle vector csv}} in file order; empty when the kit has no oracle for the id. */
	static Map<String, String[]> oracle(String modelId) throws IOException {
		Map<String, String[]> out = new LinkedHashMap<>();
		try (InputStream in = EmbeddingProbe.class.getResourceAsStream("embeddings/" + modelId + ".tsv")) {
			if (in == null)
				return out;
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
				String[] c = line.split("\t");
				if (c.length == 3)
					out.put(c[0], new String[] { c[1], c[2] });
			}
		}
		return out;
	}

	private static ObjectNode body(List<String> texts) {
		ObjectNode b = Json.MAPPER.createObjectNode();
		texts.forEach(b.putArray("input")::add);
		return b;
	}

	private static List<float[]> vectors(JunoProcess.Answer a) throws IOException {
		List<float[]> out = new ArrayList<>();
		if (a.status() != 200)
			return out;
		for (JsonNode d : a.json().path("data")) {
			JsonNode e = d.path("embedding");
			float[] v = new float[e.size()];
			for (int i = 0; i < v.length; i++)
				v[i] = (float) e.get(i).asDouble();
			out.add(v);
		}
		return out;
	}

	static double[] parse(String csv) {
		return Arrays.stream(csv.split(",")).mapToDouble(Double::parseDouble).toArray();
	}

	static double cosine(float[] a, double[] b) {
		double dot = 0, na = 0, nb = 0;
		for (int i = 0; i < Math.min(a.length, b.length); i++) {
			dot += a[i] * b[i];
			na += (double) a[i] * a[i];
			nb += b[i] * b[i];
		}
		return a.length == b.length ? dot / Math.sqrt(na * nb) : 0;
	}

	private static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += (double) a[i] * b[i];
		return s;
	}

	private static double norm(float[] v) {
		return Math.sqrt(dot(v, v));
	}

	private static String clip(String s) {
		return s.length() > 200 ? s.substring(0, 200) + "..." : s;
	}

	private static String tail(String s) {
		List<String> lines = s.lines().filter(l -> !l.isBlank()).toList();
		return clip(String.join(" | ", lines.subList(Math.max(0, lines.size() - 2), lines.size())));
	}
}
