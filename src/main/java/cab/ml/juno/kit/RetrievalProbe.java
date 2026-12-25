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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Retrieval evaluation from the command line ({@code juno ret-eval}, {@code RetrievalEvalMain}) on a three-file fixture
 * corpus with the kit's embedding model: the question check without a model, a full run with its three report files,
 * the automatic mode answering a code question and two prose questions first, and the exit codes of a usage error and
 * of a question no passage answers.
 */
final class RetrievalProbe implements KitProbe {

	private static final String MAIN = "cab.ml.juno.retrieval.eval.RetrievalEvalMain";
	private static final Duration ONCE = Duration.ofMinutes(5);

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		String heap = args.getOrDefault("serverHeap", "1g");
		Path work = Path.of(args.getOrDefault("logDir", ".")).resolve(id);
		Path docs = work.resolve("docs");
		Files.createDirectories(docs);
		Files.writeString(docs.resolve("errors.md"), "# Errors\n\n## Adapter missing\n\n"
				+ "ERR_4021 means the adapter file named in the request is not loaded on this server.\n\n## Timeouts\n\n"
				+ "A request that waits longer than the configured limit is cancelled and answers 504.\n");
		Files.writeString(docs.resolve("billing.md"),
				"# Billing\n\n## Refunds\n\nWe refund within 30 days of the purchase, to the card that paid.\n");
		Path questions = work.resolve("support.tsv");
		Files.writeString(questions, "What does ERR_4021 mean?\terrors.md\tERR_4021 means\n"
				+ "Can I get my money back after buying?\tbilling.md\trefund within 30 days\n"
				+ "What happens when a request takes too long?\terrors.md\tcancelled and answers 504\n");
		Path unanswered = work.resolve("unanswered.tsv");
		Files.writeString(unanswered, "Who founded the company?\tnowhere.md\tfounded\n");
		List<String> base = List.of("--docs", docs.toString(), "--questions", questions.toString());
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();

		JunoProcess.Result v = JunoProcess.runOnceMain(work.resolve("validate"), heap, MAIN, plus(base, "--validate"), ONCE);
		checks.add(new ProbeReport.Check("--validate checks the questions without a model, exit status 0",
				v.exit() == 0 && v.output().contains("every question has an answering passage"), tail(v.output())));

		Path out = work.resolve("report");
		JunoProcess.Result r = JunoProcess.runOnceMain(work.resolve("run"), heap, MAIN,
				plus(base, "--model", model.toAbsolutePath().toString(), "--out", out.toString()), ONCE);
		boolean files = Files.isRegularFile(out.resolve("report.html")) && Files.isRegularFile(out.resolve("report.txt"))
				&& Files.isRegularFile(out.resolve("report.tsv"));
		checks.add(new ProbeReport.Check("a full run exits 0 and writes report.html, report.txt and report.tsv",
				r.exit() == 0 && files, tail(r.output())));
		String auto = r.output().lines().filter(l -> l.strip().startsWith("AUTO ")).findFirst().orElse("");
		facts.put("auto", auto.strip());
		checks.add(new ProbeReport.Check("the automatic mode answers the code question and both prose questions first",
				auto.contains("3/3") && auto.strip().endsWith("1 1 1"), auto.strip()));

		JunoProcess.Result u = JunoProcess.runOnceMain(work.resolve("usage"), heap, MAIN, plus(base, "--bogus"), ONCE);
		checks.add(new ProbeReport.Check("an unknown flag is a usage error naming it, exit status 2",
				u.exit() == 2 && u.output().contains("--bogus"), tail(u.output())));

		JunoProcess.Result n = JunoProcess.runOnceMain(work.resolve("unanswered"), heap, MAIN,
				List.of("--docs", docs.toString(), "--questions", unanswered.toString(), "--validate"), ONCE);
		checks.add(new ProbeReport.Check("a question no passage answers fails the run, exit status 1",
				n.exit() == 1 && n.output().contains("no answering passage"), tail(n.output())));

		boolean passed = checks.stream().allMatch(ProbeReport.Check::passed);
		return new ProbeReport(id, ProbeKind.CHECK, passed, checks, List.of(), facts);
	}

	private static List<String> plus(List<String> base, String... more) {
		List<String> out = new ArrayList<>(base);
		out.addAll(List.of(more));
		return out;
	}

	private static String tail(String s) {
		String t = s.strip();
		return t.length() <= 400 ? t : t.substring(t.length() - 400);
	}
}
