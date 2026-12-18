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

import java.nio.file.Files;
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
 * The OpenAI sampling fields {@code logit_bias} and {@code n}, through the launcher in child JVMs on the CPU,
 * with the same checks in local mode and on a pipeline-parallel and a tensor-parallel cluster (two forked
 * nodes each):
 * <ul>
 * <li>a +100 bias on one token changes the greedy reply; an id outside the vocabulary and more entries than
 * {@code --max-bias-entries} are HTTP 400 naming the field;</li>
 * <li>{@code n = 3} with seed s returns choices 0..2, choice i equal to the single request with seed s + i, the
 * prompt counted once; {@code n} above {@code --max-choices} and {@code n} with a session are HTTP 400;
 * a streamed {@code n = 2} carries both indexes and one {@code [DONE]}; {@code json_object} holds per
 * choice;</li>
 * <li>{@code --max-choices 1 --max-bias-entries 0} refuses both fields; invalid flag values stop the launcher
 * with an error naming the flag;</li>
 * <li>with {@code fanOutTiming}, the wall time of one {@code n = 4} request against four sequential requests
 * under {@code --parallel 4} (median of five, 128 tokens): at most {@link #CPU_FAN_OUT_THRESHOLD} on the CPU,
 * where static batching itself gains little, and {@link #GPU_FAN_OUT_THRESHOLD} with {@code gpu=true}.</li>
 * </ul>
 * With {@code gpu=true} only the timing runs (the request checks are device-independent and run on the CPU
 * entry).
 */
final class SamplingFieldsProbe implements KitProbe {

	static final String PATH = "/v1/chat/completions";
	static final String PROMPT = "Name a colour.";
	static final String PROMPT_JSON = "Reply with JSON only: an object with a string field colour.";
	/** CPU lane: CPU static batching gains about 1.14x (kit reference run), so the bound is a real gain only. */
	static final double CPU_FAN_OUT_THRESHOLD = 0.95;
	static final double GPU_FAN_OUT_THRESHOLD = 0.6;
	private static final Duration START = Duration.ofMinutes(10);

	/** Where the server runs; each mode gets the same request checks. */
	enum Mode {
		LOCAL("local"), PIPELINE("pipeline cluster"), TENSOR("tensor cluster");

		final String label;

		Mode(String label) {
			this.label = label;
		}
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		String heap = args.getOrDefault("serverHeap", "4g");
		Path work = Path.of(args.getOrDefault("logDir", ".")).resolve(id);
		Files.createDirectories(work);
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		boolean gpu = Boolean.parseBoolean(args.getOrDefault("gpu", "false"));
		if (gpu) {
			fanOutTiming(model, heap, work, true, checks, facts);
			return new ProbeReport(id, ProbeKind.CHECK, checks.stream().allMatch(ProbeReport.Check::passed), checks,
					List.of(), facts);
		}

		for (String[] bad : new String[][] { { "--max-choices", "0" }, { "--max-bias-entries", "-1" },
				{ "--choices-stream", "random" } }) {
			List<String> a = JunoProcess.localArgs(model, 8);
			a.addAll(List.of("--cpu", bad[0], bad[1]));
			JunoProcess.Result r = JunoProcess.runOnce(work.resolve("cli" + bad[0]), heap, a, "", START);
			checks.add(new ProbeReport.Check("CLI: " + bad[0] + " " + bad[1] + " stops the launcher naming the flag",
					r.exit() != 0 && r.output().contains(bad[0]), "exit " + r.exit()));
		}

		for (Mode mode : Mode.values()) {
			try (JunoProcess s = JunoProcess.serve(work.resolve(mode.name().toLowerCase(Locale.ROOT)), heap,
					List.of("-Djuno.node.heap=" + heap), serverArgs(model, mode), START)) {
				requestChecks(s, mode.label, checks, facts);
			}
		}

		List<String> restricted = serverArgs(model, Mode.LOCAL);
		restricted.addAll(List.of("--max-choices", "1", "--max-bias-entries", "0"));
		try (JunoProcess s = JunoProcess.serve(work.resolve("restricted"), heap, restricted, START)) {
			String m = s.modelId();
			JunoProcess.Answer a = s.post(PATH, body(m, PROMPT, 4).put("n", 2).toString());
			checks.add(new ProbeReport.Check("--max-choices 1: n = 2 is HTTP 400 naming --max-choices",
					a.status() == 400 && a.body().contains("--max-choices"), GrammarProbe.describe(a)));
			ObjectNode b = body(m, PROMPT, 4);
			b.putObject("logit_bias").put("1", 1);
			a = s.post(PATH, b.toString());
			checks.add(new ProbeReport.Check("--max-bias-entries 0: any logit_bias entry is HTTP 400",
					a.status() == 400 && a.body().contains("logit_bias"), GrammarProbe.describe(a)));
		}

		if (Boolean.parseBoolean(args.getOrDefault("fanOutTiming", "false")))
			fanOutTiming(model, heap, work, false, checks, facts);

		return new ProbeReport(id, ProbeKind.CHECK, checks.stream().allMatch(ProbeReport.Check::passed), checks,
				List.of(), facts);
	}

	private static void requestChecks(JunoProcess s, String where, List<ProbeReport.Check> checks,
			Map<String, Object> facts) throws Exception {
		String m = s.modelId();
		int vocab = s.get("/v1/models").json().path("data").path(0).path("x_juno_vocab_size").asInt(0);
		facts.put("vocabSize", vocab);

		JunoProcess.Answer plain = s.post(PATH, body(m, PROMPT, 8).toString());
		ObjectNode favoured = body(m, PROMPT, 8);
		favoured.putObject("logit_bias").put(Integer.toString(vocab / 2), 100);
		JunoProcess.Answer biased = s.post(PATH, favoured.toString());
		checks.add(new ProbeReport.Check(where + ": logit_bias +100 on one token changes the greedy reply (output)",
				plain.status() == 200 && biased.status() == 200
						&& !GrammarProbe.content(plain).equals(GrammarProbe.content(biased)),
				GrammarProbe.describe(plain) + " / " + GrammarProbe.describe(biased)));

		ObjectNode outside = body(m, PROMPT, 4);
		outside.putObject("logit_bias").put(Integer.toString(vocab), 1);
		JunoProcess.Answer a = s.post(PATH, outside.toString());
		checks.add(new ProbeReport.Check(where + ": a logit_bias id outside the vocabulary is HTTP 400 naming logit_bias",
				a.status() == 400 && a.body().contains("logit_bias"), GrammarProbe.describe(a)));
		ObjectNode many = body(m, PROMPT, 4);
		ObjectNode entries = many.putObject("logit_bias");
		for (int i = 0; i < 301; i++)
			entries.put(Integer.toString(i), 1);
		a = s.post(PATH, many.toString());
		checks.add(new ProbeReport.Check(where + ": 301 logit_bias entries are HTTP 400 naming --max-bias-entries",
				a.status() == 400 && a.body().contains("--max-bias-entries"), GrammarProbe.describe(a)));

		JunoProcess.Answer three = s.post(PATH, sampled(m, 7).put("n", 3).toString());
		JsonNode choices = three.status() == 200 ? three.json().path("choices") : Json.MAPPER.createArrayNode();
		boolean indexed = choices.size() == 3;
		for (int i = 0; indexed && i < 3; i++)
			indexed = choices.path(i).path("index").asInt(-1) == i;
		checks.add(new ProbeReport.Check(where + ": n = 3 returns choices with indexes 0, 1, 2", indexed,
				"HTTP " + three.status() + ", " + choices.size() + " choices"));
		boolean equal = indexed;
		int promptTokens = -1;
		for (int i = 0; equal && i < 3; i++) {
			JunoProcess.Answer single = s.post(PATH, sampled(m, 7 + i).toString());
			if (i == 0 && single.status() == 200)
				promptTokens = single.json().path("usage").path("prompt_tokens").asInt();
			equal = single.status() == 200 && GrammarProbe.content(single)
					.equals(choices.path(i).path("message").path("content").asText(""));
		}
		checks.add(new ProbeReport.Check(where + ": with seed s, choice i equals the single request with seed s + i",
				equal, indexed ? "compared 3 choices" : "no choices"));
		checks.add(new ProbeReport.Check(where + ": usage counts the prompt once",
				indexed && three.json().path("usage").path("prompt_tokens").asInt() == promptTokens,
				"prompt_tokens " + (indexed ? three.json().path("usage").path("prompt_tokens").asInt() : -1)
						+ ", single " + promptTokens));

		a = s.post(PATH, body(m, PROMPT, 4).put("n", 17).toString());
		checks.add(new ProbeReport.Check(where + ": n = 17 (above --max-choices 16) is HTTP 400 naming n",
				a.status() == 400 && a.body().contains("\"n\""), GrammarProbe.describe(a)));
		a = s.post(PATH, body(m, PROMPT, 4).put("n", 2).put("x_juno_session_id", "kit-session").toString());
		checks.add(new ProbeReport.Check(where + ": n = 2 with x_juno_session_id is HTTP 400",
				a.status() == 400 && a.body().contains("x_juno_session_id"), GrammarProbe.describe(a)));

		a = s.post(PATH, sampled(m, 3).put("n", 2).put("stream", true).toString());
		List<Integer> indexes = streamIndexes(a.body());
		boolean oneDone = a.body().split("data: \\[DONE\\]", -1).length == 2;
		checks.add(new ProbeReport.Check(where + ": streamed n = 2 carries indexes 0 and 1 and one [DONE]",
				a.status() == 200 && indexes.contains(0) && indexes.contains(1) && oneDone,
				"HTTP " + a.status() + ", indexes " + indexes.stream().distinct().toList()));

		ObjectNode json = body(m, PROMPT_JSON, 48).put("n", 2);
		json.putObject("response_format").put("type", "json_object");
		a = s.post(PATH, json.toString());
		boolean bothJson = a.status() == 200 && a.json().path("choices").size() == 2;
		for (int i = 0; bothJson && i < 2; i++)
			bothJson = GrammarProbe.object(a.json().path("choices").path(i).path("message").path("content")
					.asText("")) != null;
		checks.add(new ProbeReport.Check(where + ": json_object with n = 2: both choices parseable JSON objects",
				bothJson, "HTTP " + a.status()));
	}

	/**
	 * One {@code n = 4} request against four sequential single requests, 128 tokens, {@code --parallel 4}, five
	 * rounds each; the medians are published and the ratio is checked against the lane's threshold.
	 */
	private static void fanOutTiming(Path model, String heap, Path work, boolean gpu, List<ProbeReport.Check> checks,
			Map<String, Object> facts) throws Exception {
		double threshold = gpu ? GPU_FAN_OUT_THRESHOLD : CPU_FAN_OUT_THRESHOLD;
		List<String> a = JunoProcess.localArgs(model, 128);
		a.addAll(List.of(gpu ? "--gpu" : "--cpu", "--parallel", "4"));
		try (JunoProcess s = JunoProcess.serve(work.resolve("fan-out-timing"), heap, a, START)) {
			String m = s.modelId();
			ObjectNode fixed = body(m, PROMPT, 128).put("min_tokens", 128);
			s.post(PATH, fixed.toString());
			long[] fan = new long[5];
			long[] seq = new long[5];
			for (int r = 0; r < 5; r++) {
				long t0 = System.nanoTime();
				s.post(PATH, fixed.deepCopy().put("n", 4).toString());
				fan[r] = System.nanoTime() - t0;
				t0 = System.nanoTime();
				for (int i = 0; i < 4; i++)
					s.post(PATH, fixed.toString());
				seq[r] = System.nanoTime() - t0;
			}
			double fanMs = median(fan) / 1e6;
			double seqMs = median(seq) / 1e6;
			double ratio = fanMs / seqMs;
			facts.put("fanOutN4MedianMs", Math.round(fanMs));
			facts.put("fourSequentialMedianMs", Math.round(seqMs));
			facts.put("fanOutRatio", Math.round(ratio * 1000) / 1000.0);
			facts.put("fanOutRoundsMs", Arrays.stream(fan).map(v -> v / 1_000_000).boxed().toList());
			facts.put("sequentialRoundsMs", Arrays.stream(seq).map(v -> v / 1_000_000).boxed().toList());
			checks.add(new ProbeReport.Check("timing" + (gpu ? ", GPU" : ", CPU") + ": n = 4 wall <= " + threshold
					+ "x four sequential requests (--parallel 4, 128 tokens, median of 5)", ratio <= threshold,
					String.format(Locale.ROOT, "%.0f ms / %.0f ms = %.3f", fanMs, seqMs, ratio)));
		}
	}

	/** The launcher arguments for a greedy CPU server in {@code mode}; the clusters fork two nodes. */
	static List<String> serverArgs(Path model, Mode mode) {
		List<String> a = JunoProcess.localArgs(model, 16);
		a.add("--cpu");
		if (mode == Mode.LOCAL)
			return a;
		int nodes = a.indexOf("--nodes");
		a.set(nodes + 1, "2");
		a.remove("--local");
		a.addAll(List.of("--pType", mode == Mode.PIPELINE ? "pipeline" : "tensor"));
		return a;
	}

	static ObjectNode body(String model, String prompt, int maxTokens) {
		return GrammarProbe.body(model, prompt, maxTokens);
	}

	/** A stochastic request whose draw depends on its seed. */
	static ObjectNode sampled(String model, long seed) {
		return body(model, PROMPT, 8).put("temperature", 0.9).put("top_p", 1.0).put("x_juno_top_k", 0)
				.put("seed", seed);
	}

	static List<Integer> streamIndexes(String sse) {
		List<Integer> out = new ArrayList<>();
		for (String line : sse.split("\n")) {
			if (!line.startsWith("data: {"))
				continue;
			try {
				for (JsonNode c : Json.MAPPER.readTree(line.substring(6)).path("choices"))
					out.add(c.path("index").asInt(-1));
			} catch (Exception ignored) {
				// A malformed chunk leaves its index out, and the check reports the indexes it saw.
			}
		}
		return out;
	}

	private static long median(long[] v) {
		long[] s = v.clone();
		Arrays.sort(s);
		return s[s.length / 2];
	}
}
