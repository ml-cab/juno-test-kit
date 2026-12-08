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

import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * What moondream2 sees in a known photo: a family with children at a kitchen counter, a bowl of bananas and grapes
 * in front of them, shelves and a pegboard behind (CC0, see the kit README). The image goes through batched prefill
 * twice, once in 32-token windows (the image's placeholder tokens span many windows) and once in a single window
 * over the whole prompt, and each caption must name a child and a fruit.
 *
 * <p>A caption that names neither, and describes an empty kitchen with shelves, is the image's top-left patches
 * spliced at every image position: patch numbering restarted in each prefill window. The single-window run
 * separates that from a vision path that fails outright. Each check accepts a few words for the same thing, so a
 * small change in wording between hosts does not fail it; "orange" is left out, as a colour it can describe the
 * kitchen alone.
 */
final class VisionContentProbe implements KitProbe {

	static final String PATH = "/v1/vision/chat";
	static final String PROMPT = "What is in this image?";
	static final int MAX_TOKENS = 100;
	/** Several windows over the image, and one window over the whole prompt (about 741 tokens). */
	static final List<String> PREFILL_BATCHES = List.of("32", "1024");
	static final Pattern CHILD = Pattern.compile("\\b(child|children|kids?|girls?|boys?|baby|babies)\\b");
	static final Pattern FRUIT = Pattern.compile("\\b(fruits?|bananas?|apples?|grapes?)\\b");
	private static final Duration START = Duration.ofMinutes(10);

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		String heap = args.getOrDefault("serverHeap", "6g");
		Path work = Path.of(args.getOrDefault("logDir", ".")).resolve(id);
		Path image = Path.of(args.getOrDefault("image", Path.of(System.getProperty("juno.kit.root", "."))
				.resolve("scripts/performance-tests/fixtures/family-breakfast.jpeg").toString()));
		List<String> batches = List.of(args.getOrDefault("prefillBatches", String.join(",", PREFILL_BATCHES))
				.split(","));
		List<ProbeReport.Check> checks = new ArrayList<>();
		Map<String, Object> facts = new LinkedHashMap<>();
		for (String raw : batches) {
			String pb = raw.trim();
			List<String> a = JunoProcess.localArgs(model, MAX_TOKENS);
			a.addAll(List.of("--cpu", "--prefill", "batched", "--prefill-batch", pb));
			JunoProcess s = JunoProcess.serve(work.resolve("prefill-batch-" + pb), heap, a, START);
			JunoProcess.Answer answer;
			try {
				answer = s.postImage(PATH, image, GrammarProbe.body(s.modelId(), PROMPT, MAX_TOKENS).toString());
			} finally {
				s.close();
			}
			String caption = GrammarProbe.content(answer);
			checks.addAll(checks("--prefill-batch " + pb + ": ", answer.status(), caption,
					GrammarProbe.describe(answer)));
			facts.put("prefillBatch" + pb + ".caption", caption);
		}
		facts.put("image", image.getFileName().toString());
		return new ProbeReport(id, ProbeKind.CHECK, checks.stream().allMatch(ProbeReport.Check::passed), checks,
				List.of(), facts);
	}

	/** One run's checks: an answer, and a caption that names a child and a fruit. */
	static List<ProbeReport.Check> checks(String label, int status, String caption, String detail) {
		String lower = caption.toLowerCase(Locale.ROOT);
		boolean ok = status == 200 && !caption.isBlank();
		return List.of(new ProbeReport.Check(label + "a caption", ok, detail),
				new ProbeReport.Check(label + "the caption names a child", ok && CHILD.matcher(lower).find(), detail),
				new ProbeReport.Check(label + "the caption names a fruit", ok && FRUIT.matcher(lower).find(),
						detail));
	}
}
