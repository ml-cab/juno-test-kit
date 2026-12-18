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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

/**
 * A reranker (cross-encoder) served by {@code juno local --api-port}: the model list names it a reranker,
 * {@code POST /v1/rerank} scores every fixture pair within {@link #MAX_RANGE_SHARE} (argument {@code maxRangeShare}: 0.02
 * for a decoder reranker on the 8-bit CPU kernels) of the float64 oracle's score
 * range and orders the documents of each query as the oracle does, {@code top_n} keeps the best, and the
 * refusals: a blank query, an embedding field, a pair over the context (never truncated), and the routes that
 * generate text or embeddings answer HTTP 400. With {@code refusals=true} also the CLI: the rerank console, and
 * cluster, LoRA training and merge refusing the file in one {@code ERROR:} line with exit status 1.
 *
 * <p>Args: {@code model} (the file), {@code modelId} (its entry in the kit's list, which names the oracle
 * resource {@code rerank/<modelId>.tsv}: id, query, document, oracle score), {@code refusals}, {@code serverHeap},
 * {@code logDir}.
 */
final class RerankProbe implements KitProbe {

	/** Encoders multiply in float: Juno and the oracle agree to rounding, so the bound is tight. */
	static final double MAX_RANGE_SHARE = 0.001;
	private static final Duration START = Duration.ofMinutes(5);
	private static final Duration ONCE = Duration.ofMinutes(5);

	/** One fixture pair and the oracle's score. */
	record Pair(String id, String query, String document, double oracle) {
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		String modelId = args.getOrDefault("modelId", "");
		String heap = args.getOrDefault("serverHeap", "2g");
		Path work = Path.of(args.getOrDefault("logDir", ".")).resolve(id);
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		List<Pair> pairs = oracle(modelId);

		try (JunoProcess s = JunoProcess.serve(work.resolve("server"), heap,
				List.of("--model-path", model.toAbsolutePath().toString(), "--local", "--cpu"), START)) {
			JsonNode m = s.get("/v1/models").json().path("data").path(0);
			int context = m.path("x_juno_context_length").asInt(-1);
			facts.put("servedId", m.path("id").asText());
			facts.put("contextLength", context);
			checks.add(new ProbeReport.Check("/v1/models names the model a reranker",
					"rerank".equals(m.path("x_juno_capability").asText()), m.toString()));

			if (pairs.isEmpty()) {
				checks.add(new ProbeReport.Check("scores match the float64 oracle", false,
						"no oracle for model id '" + modelId + "'"));
			} else {
				parity(s, pairs, checks, facts,
						Double.parseDouble(args.getOrDefault("maxRangeShare", String.valueOf(MAX_RANGE_SHARE))));
				Map<String, List<Pair>> byQuery = byQuery(pairs);
				List<Pair> group = byQuery.values().stream().filter(g -> g.size() > 1).findFirst().orElseThrow();
				JunoProcess.Answer a = s.post("/v1/rerank", body(group.get(0).query(), group).put("top_n", 1).toString());
				JsonNode results = a.status() == 200 ? a.json().path("results") : null;
				int best = bestOracle(group);
				checks.add(new ProbeReport.Check("top_n 1 returns the oracle's best document",
						results != null && results.size() == 1 && results.get(0).path("index").asInt() == best,
						a.status() + " " + clip(a.body())));
			}

			String doc = "The giant panda is a bear species endemic to China.";
			JunoProcess.Answer a = s.post("/v1/rerank", "{\"query\":\"\",\"documents\":[\"" + doc + "\"]}");
			checks.add(new ProbeReport.Check("a blank query is HTTP 400 naming query",
					a.status() == 400 && a.body().contains("\"query\""), a.status() + " " + clip(a.body())));
			a = s.post("/v1/rerank", "{\"query\":\"panda\",\"documents\":[\"" + doc + "\"],\"dimensions\":64}");
			checks.add(new ProbeReport.Check("an embedding field (dimensions) is HTTP 400 naming it",
					a.status() == 400 && a.body().contains("\"dimensions\""), a.status() + " " + clip(a.body())));
			a = s.post("/v1/rerank", body("panda", List.of(new Pair("x", "panda", "word ".repeat(Math.max(context, 1) + 8),
					0))).toString());
			checks.add(new ProbeReport.Check("a pair over the context is HTTP 400 naming the limit, never truncated",
					a.status() == 400 && a.body().contains("context_length_exceeded")
							&& a.body().contains(String.valueOf(context)),
					a.status() + " " + clip(a.body())));

			JunoProcess.Answer chat = s.post("/v1/chat/completions",
					"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
			JunoProcess.Answer emb = s.post("/v1/embeddings", "{\"input\":[\"hi\"]}");
			JunoProcess.Answer infer = s.post("/v1/inference", "{\"prompt\":\"hi\"}");
			checks.add(new ProbeReport.Check("chat completions, embeddings and /v1/inference are HTTP 400 naming the model",
					chat.status() == 400 && chat.body().contains("model_is_rerank_only") && emb.status() == 400
							&& emb.body().contains("model_is_rerank_only") && infer.status() == 400
							&& infer.body().contains("MODEL_IS_RERANK_ONLY"),
					"chat " + chat.status() + ", embeddings " + emb.status() + ", inference " + infer.status()));
		}

		if (Boolean.parseBoolean(args.getOrDefault("refusals", "false")))
			refusals(model, heap, work, checks);
		boolean passed = checks.stream().allMatch(ProbeReport.Check::passed);
		return new ProbeReport(id, ProbeKind.CHECK, passed, checks, List.of(), facts);
	}

	/** One request per query of the fixture; every score against the oracle, and each query's order. */
	private static void parity(JunoProcess s, List<Pair> pairs, List<ProbeReport.Check> checks,
			Map<String, Object> facts, double maxRangeShare) throws IOException, InterruptedException {
		Map<String, Double> served = new LinkedHashMap<>();
		boolean ordered = true;
		String disorder = "";
		long ms = 0;
		for (List<Pair> group : byQuery(pairs).values()) {
			long t0 = System.nanoTime();
			JunoProcess.Answer a = s.post("/v1/rerank", body(group.get(0).query(), group).toString());
			ms += (System.nanoTime() - t0) / 1_000_000;
			if (a.status() != 200) {
				checks.add(new ProbeReport.Check("POST /v1/rerank answers every fixture query", false,
						group.get(0).id() + ": " + a.status() + " " + clip(a.body())));
				return;
			}
			JsonNode results = a.json().path("results");
			List<Integer> order = new ArrayList<>();
			for (JsonNode r : results) {
				int i = r.path("index").asInt();
				served.put(group.get(i).id(), r.path("relevance_score").asDouble());
				order.add(i);
			}
			if (!order.equals(oracleOrder(group))) {
				ordered = false;
				disorder = group.get(0).id() + ": " + order + " vs oracle " + oracleOrder(group);
			}
		}
		Result r = compare(pairs, served);
		int expected = servable(pairs);
		facts.put("pairs", served.size());
		facts.put("scoreMs", ms);
		facts.put("maxOracleDiff", r.worst());
		facts.put("rangeShare", r.share());
		checks.add(new ProbeReport.Check("every fixture pair scored within " + maxRangeShare
				+ " of the oracle's score range", served.size() == expected && r.share() <= maxRangeShare,
				String.format(Locale.ROOT, "%d of %d pairs; max |Juno - oracle| %.6f at %s = %.6f of range %.3f",
						served.size(), expected, r.worst(), r.worstId(), r.share(), r.range())));
		checks.add(new ProbeReport.Check("each query's documents in the oracle's order", ordered,
				ordered ? "all queries" : disorder));
	}

	/**
	 * The fixture pairs the endpoint scores: those with a non-blank query. A blank-query pair is in the fixture for the
	 * engine's own parity tests; over REST it is refused by design, which {@link #refusals} checks separately.
	 */
	static int servable(List<Pair> pairs) {
		return byQuery(pairs).values().stream().mapToInt(List::size).sum();
	}

	/** The largest score difference, where, and its share of the oracle's range. */
	record Result(double worst, String worstId, double range, double share) {
	}

	static Result compare(List<Pair> pairs, Map<String, Double> served) {
		double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY, worst = 0;
		String worstId = "";
		for (Pair p : pairs) {
			lo = Math.min(lo, p.oracle());
			hi = Math.max(hi, p.oracle());
			Double got = served.get(p.id());
			if (got == null)
				continue;
			double d = Math.abs(got - p.oracle());
			if (d > worst) {
				worst = d;
				worstId = p.id();
			}
		}
		double range = hi > lo ? hi - lo : 1;
		return new Result(worst, worstId, range, worst / range);
	}

	/** Document indices of a query's pairs, best oracle score first. */
	static List<Integer> oracleOrder(List<Pair> group) {
		List<Integer> idx = new ArrayList<>();
		for (int i = 0; i < group.size(); i++)
			idx.add(i);
		idx.sort((x, y) -> Double.compare(group.get(y).oracle(), group.get(x).oracle()));
		return idx;
	}

	private static int bestOracle(List<Pair> group) {
		return oracleOrder(group).get(0);
	}

	/** The pairs grouped by query, in file order; a blank query (refused over REST) is left out. */
	static Map<String, List<Pair>> byQuery(List<Pair> pairs) {
		Map<String, List<Pair>> out = new LinkedHashMap<>();
		for (Pair p : pairs)
			if (!p.query().isBlank())
				out.computeIfAbsent(p.query(), q -> new ArrayList<>()).add(p);
		return out;
	}

	private static void refusals(Path model, String heap, Path work, List<ProbeReport.Check> checks) throws Exception {
		String path = model.toAbsolutePath().toString();
		JunoProcess.Result r = JunoProcess.runOnce(work.resolve("console"), heap,
				List.of("--model-path", path, "--local", "--cpu"),
				"what is panda? || hi || The giant panda is a bear species endemic to China.\nexit\n", ONCE);
		checks.add(new ProbeReport.Check("the rerank console ranks the two documents",
				r.exit() == 0 && r.output().contains("rerank> ") && r.output().contains("1. [")
						&& r.output().contains("2. ["),
				tail(r.output())));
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
		boolean ok = r.exit() == 1 && r.output().lines().anyMatch(l -> l.startsWith("ERROR: ") && l.contains("reranker"));
		return new ProbeReport.Check(mode + " refuses the file in one ERROR: line, exit status 1", ok,
				"exit " + r.exit() + ", " + tail(r.output()));
	}

	/** The fixture pairs and oracle scores of a model, in file order; empty when the kit has none. */
	static List<Pair> oracle(String modelId) throws IOException {
		List<Pair> out = new ArrayList<>();
		try (InputStream in = RerankProbe.class.getResourceAsStream("rerank/" + modelId + ".tsv")) {
			if (in == null)
				return out;
			for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
				String[] c = line.split("\t", -1);
				if (c.length == 4)
					out.add(new Pair(c[0], c[1], c[2], Double.parseDouble(c[3])));
			}
		}
		return out;
	}

	private static ObjectNode body(String query, List<Pair> docs) {
		ObjectNode b = Json.MAPPER.createObjectNode();
		b.put("query", query);
		docs.forEach(p -> b.withArray("documents").add(p.document()));
		return b;
	}

	private static String clip(String s) {
		return s.length() > 200 ? s.substring(0, 200) + "..." : s;
	}

	private static String tail(String s) {
		List<String> lines = s.lines().filter(l -> !l.isBlank()).toList();
		return clip(String.join(" | ", lines.subList(Math.max(0, lines.size() - 2), lines.size())));
	}
}
