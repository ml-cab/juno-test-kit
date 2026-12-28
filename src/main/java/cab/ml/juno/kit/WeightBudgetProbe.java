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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import cab.ml.juno.coordinator.PrefillChunkDefaults;
import cab.ml.juno.node.BatchForwardRequest;
import cab.ml.juno.node.CpuMatVec;
import cab.ml.juno.node.CudaMatVec;
import cab.ml.juno.node.ForwardPassHandler;
import cab.ml.juno.node.ForwardPassHandlerLoader;
import cab.ml.juno.node.GgufReader;
import cab.ml.juno.node.GpuContext;
import cab.ml.juno.node.LlamaConfig;
import cab.ml.juno.node.ShardContext;
import cab.ml.juno.tokenizer.GgufTokenizer;

/**
 * The device memory budget of a weight upload, on one model with {@code --gpu-layers auto}: the handler logs what the
 * weights will take before it uploads them, and that figure is within 5% of the memory the driver then attributes to
 * this process for them; a format without a packed kernel ({@code expanded} names it) is announced once, a packed file
 * is not; and a prefill of {@code nPrompt} tokens runs beside the weights without a fallback for want of device memory.
 */
final class WeightBudgetProbe implements KitProbe {

	static final double TOLERANCE = 0.05;
	private static final Pattern BUDGET = Pattern.compile("weight upload budget (\\d+) MiB");
	static final String EXPANDED = "weights expanded to";
	private static final List<String> OUT_OF_MEMORY = List.of("OOM", "out of device memory", "insufficient GPU VRAM");

	/** What one load and prefill showed; {@code heldMiB} is 0 where the driver gives no figure per process. */
	record Load(List<String> loadMessages, List<String> prefillMessages, long heldMiB, int prefilled) {
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model"));
		boolean gpu = Boolean.parseBoolean(args.getOrDefault("gpu", "true"));
		Load load = load(model, KitProbe.intArg(args, "nPrompt", 512), gpu);
		List<ProbeReport.Check> checks = checks(load, args.getOrDefault("expanded", ""));
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("budgetMiB", budgetMiB(load.loadMessages()));
		facts.put("heldMiB", load.heldMiB());
		facts.put("promptTokens", load.prefilled());
		return new ProbeReport(id, ProbeKind.CHECK, checks.stream().allMatch(ProbeReport.Check::passed), checks,
				List.of(), facts);
	}

	private static Load load(Path model, int nPrompt, boolean gpu) throws Exception {
		ShardContext shard;
		int[] ids;
		try (GgufReader r = GgufReader.open(model)) {
			LlamaConfig c = LlamaConfig.from(r);
			shard = new ShardContext("n0", 0, c.numLayers(), true, true, c.vocabSize(), c.hiddenDim(), c.numHeads());
			ids = GgufTokenizer.load(r).encode(QualityProbe.text());
		}
		int[] prompt = Arrays.copyOf(ids, Math.min(ids.length, nPrompt));
		GpuContext device = gpu ? GpuContext.shared(0) : null;
		// The backend's context and libraries take device memory of their own: read before the weights, not from zero.
		var backend = gpu ? new CudaMatVec(device) : CpuMatVec.INSTANCE;
		long before = ownMiB(gpu);
		try (NoticeCapture log = NoticeCapture.install()) {
			ForwardPassHandler handler = ForwardPassHandlerLoader.load(model, shard, backend);
			long held = ownMiB(gpu) - before;
			List<String> atLoad = log.messages();
			int width = PrefillChunkDefaults.resolve(PrefillChunkDefaults.Surface.LOCAL_REPL, null, true, device,
					List.of(handler));
			for (int start = 0; start < prompt.length; start += width)
				handler.forwardBatch(BatchForwardRequest.withTokens("weight-budget",
						Arrays.copyOfRange(prompt, start, Math.min(prompt.length, start + width)), start), shard)
						.lastLogits();
			List<String> all = log.messages();
			handler.evict("weight-budget");
			handler.releaseGpuResources();
			return new Load(atLoad, all.subList(atLoad.size(), all.size()), held, prompt.length);
		}
	}

	private static long ownMiB(boolean gpu) {
		return gpu ? GpuLoad.computeApps(GpuLoad.query(GpuLoad.COMPUTE_APPS), Set.of(ProcessHandle.current().pid()))
				.ownMiB() : 0;
	}

	static List<ProbeReport.Check> checks(Load load, String expanded) {
		List<ProbeReport.Check> checks = new ArrayList<>();
		long budget = budgetMiB(load.loadMessages());
		checks.add(new ProbeReport.Check("the weight upload states its device memory budget", budget > 0,
				budget > 0 ? budget + " MiB"
						: "no budget in the engine log" + (load.heldMiB() > 0 ? "" : ": no weights were uploaded")));
		double ratio = load.heldMiB() > 0 ? (double) budget / load.heldMiB() : Double.NaN;
		checks.add(new ProbeReport.Check("the budget is within 5% of the device memory the weights hold",
				budget > 0 && (load.heldMiB() <= 0 || Math.abs(ratio - 1) <= TOLERANCE),
				load.heldMiB() <= 0 ? "no device memory reading for this process"
						: String.format(Locale.ROOT, "%d MiB budgeted, %d MiB held (%.3f)", budget, load.heldMiB(),
								ratio)));
		List<String> notices = load.loadMessages().stream().filter(m -> m.contains(EXPANDED)).toList();
		checks.add(expanded.isEmpty()
				? new ProbeReport.Check("a packed file is not announced as expanded", notices.isEmpty(),
						notices.isEmpty() ? "no notice" : notices.get(0))
				: new ProbeReport.Check(expanded + " weights are announced as expanded, once",
						notices.size() == 1 && notices.get(0).contains(expanded),
						notices.isEmpty() ? "no notice" : notices.size() + " notice(s): " + notices.get(0)));
		List<String> fallbacks = load.prefillMessages().stream()
				.filter(m -> OUT_OF_MEMORY.stream().anyMatch(m::contains)).toList();
		checks.add(new ProbeReport.Check(
				"a prefill of " + load.prefilled() + " tokens runs beside the weights without running out of device memory",
				fallbacks.isEmpty(), fallbacks.isEmpty() ? "no fallback" : fallbacks.get(0)));
		return checks;
	}

	/** The MiB of the first budget line, 0 without one. */
	static long budgetMiB(List<String> messages) {
		return messages.stream().map(BUDGET::matcher).filter(Matcher::find).mapToLong(m -> Long.parseLong(m.group(1)))
				.findFirst().orElse(0);
	}
}
