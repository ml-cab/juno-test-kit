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


import cab.ml.juno.player.models.SupportedModel;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Every probe the kit can run. Reference costs are seconds on the reference host (Xeon E5-1650 v2, 12
 * threads, GTX 1080), rounded up from its end-to-end runs of 2026-10-28; {@link #REFERENCE_CALIBRATION_MS} is
 * the first run's calibration median. The ROCm unit-test probe's cost is the CUDA one's. The kernel-width probe cannot run there (128-bit integer vectors), so its
 * cost is an estimate: 24 kernel-timing JVMs of about 7 s each.
 * Priority 0 runs in every run; otherwise probes that unblock a plan row come first under {@code --budget}.
 */
final class ProbeCatalog {

	/** The reference host's calibration median, ms per call of the Q4_K 4096x4096 decode kernel. */
	static final double REFERENCE_CALIBRATION_MS = 0.9075;

	private static final Set<String> QUICK_CPU_GPU = Set.of("quick", "cpu", "gpu");
	private static final Set<String> QUICK_CPU = Set.of("quick", "cpu");
	private static final Set<String> QUICK_GPU = Set.of("quick", "gpu");
	private static final Set<String> GPU = Set.of("gpu");
	private static final Set<String> CPU = Set.of("cpu");

	/** The modules whose tests need no model file and no GPU, as the build documentation lists them. */
	static final String UNIT_TEST_MODULES = "tokenizer,lora,node,coordinator,sampler,kvcache,health,registry,vision,"
			+ "metrics,juno-player";

	/**
	 * Each GPU probe's own peak device memory on the reference host (GTX 1080, 8 GiB) in MiB, the probe and every
	 * process it starts, from the kit's runs there. A probe needs a GPU with at least this, rounded up to 512 MiB:
	 * with less it would fail on memory, not on what it checks.
	 */
	static final Map<String, Integer> MEASURED_DEVICE_PEAK_MIB = Map.ofEntries(Map.entry("gpu.live.tinyllama", 2748),
			Map.entry("gpu.throughput.tinyllama.512", 1134), Map.entry("gpu.throughput.tinyllama.2048", 1666),
			Map.entry("gpu.residency.tinyllama", 2742), Map.entry("gpu.packed-kquant.tinyllama.static", 1154),
			Map.entry("gpu.packed-kquant.tinyllama.continuous", 960),
			Map.entry("gpu.packed-kquant.llama-3.2-1b-q4_0", 1312), Map.entry("gpu.packed-kquant.llama-3.2-1b-iq4_nl", 1312),
			Map.entry("gpu.packed-kquant.tinyllama-1.1b-q2_k", 926), Map.entry("gpu.packed-kquant.tinyllama-1.1b-q3_k", 934),
			Map.entry("gpu.packed-kquant.tinyllama-1.1b-q5_k", 1170), Map.entry("gpu.packed-kquant.tinyllama-1.1b-q8_0", 1680),
			Map.entry("gpu.live.qwen2.5-3b", 6960),
			Map.entry("gpu.live.phi-3.5-mini", 7596),
			Map.entry("gpu.live.mistral-7b", 7306), Map.entry("gpu.live.qwen3-1.7b", 5328),
			Map.entry("gpu.consistency.tinyllama", 950), Map.entry("gpu.context-policy.phi-3.5-mini", 5038),
			Map.entry("gpu.kv-quality.tinyllama-1.1b", 992), Map.entry("gpu.kv-quality.qwen2.5-3b", 2488),
			Map.entry("gpu.kv-quality.phi-3.5-mini", 3384), Map.entry("gpu.kv-quality.mistral-7b", 4796),
			Map.entry("gpu.kv-prefill.tinyllama-1.1b", 1172), Map.entry("gpu.kv-prefill.qwen2.5-3b", 2730),
			Map.entry("gpu.kv-prefill.phi-3.5-mini", 3824), Map.entry("gpu.kv-prefill.mistral-7b", 5266),
			Map.entry("gpu.long-prompt.tinyllama", 1142), Map.entry("gpu.long-prompt.mistral-7b", 5536),
			Map.entry("gpu.throughput.tinyllama-1.1b.128", 992), Map.entry("gpu.throughput.qwen2.5-3b.128", 2424),
			Map.entry("gpu.throughput.qwen2.5-3b.512", 2640), Map.entry("gpu.throughput.qwen2.5-3b.2048", 3420),
			Map.entry("gpu.throughput.phi-3.5-mini.128", 2812), Map.entry("gpu.throughput.phi-3.5-mini.512", 3234),
			Map.entry("gpu.throughput.phi-3.5-mini.2048", 4726),
			Map.entry("gpu.throughput.mistral-7b.128", 4660), Map.entry("gpu.throughput.mistral-7b.512", 4986),
			Map.entry("gpu.throughput.mistral-7b.2048", 6300), Map.entry("gpu.parallel.tinyllama", 1002),
			Map.entry("gpu.schedule.tinyllama", 1002), Map.entry("gpu.mixed-prefill.tinyllama", 936),
			Map.entry("gpu.prefill-batch.tinyllama", 922), Map.entry("gpu.lora.tinyllama", 4066),
			Map.entry("gpu.vision.moondream2", 118), Map.entry("gpu.unit-tests", 4144),
			Map.entry("gpu.kernel-timing", 514));

	static long deviceMinimum(int peakMiB) {
		return (long) ((peakMiB + 511) / 512 * 512) << 20;
	}

	private ProbeCatalog() {
	}

	static List<Probe> all() {
		return withMeasuredDeviceMemory(entries());
	}

	private static List<Probe> withMeasuredDeviceMemory(List<Probe> probes) {
		return probes.stream().map(p -> {
			Integer peak = MEASURED_DEVICE_PEAK_MIB.get(p.id());
			return peak == null ? p
					: new Probe(p.id(), p.title(), p.kind(), p.suites(),
							p.requirements().withDeviceMemory(deviceMinimum(peak)), p.models(), p.refCostSeconds(),
							p.priority(), p.mainClass(), p.args(), p.timeoutSeconds(), p.heap());
		}).toList();
	}

	private static List<Probe> entries() {
		SupportedModel tiny = KitModels.byId("tinyllama-1.1b");
		return List.of(
				new Probe("env", "Environment: JVM vector widths, Juno's CUDA and ROCm probes", ProbeKind.READING,
						QUICK_CPU_GPU, Requirements.cpu(0), List.of(), 5, 0, "EnvProbe", Map.of(), 300, "512m"),
				new Probe("calibration", "Calibration: Q4_K decode kernel, all threads", ProbeKind.READING,
						QUICK_CPU_GPU, Requirements.cpu(2L << 30), List.of(), 10, 0, "CalibrationProbe", Map.of(), 900,
						"2g"),
				new Probe("cpu.kernel-width", "CPU integer kernels, 128-bit against 256-bit, 1 and all threads",
						ProbeKind.READING, QUICK_CPU, Requirements.intVectorBits(256), List.of(), 170, 1,
						"KernelWidthProbe", Map.of(), 3600, "512m"),
				new Probe("cpu.live.tinyllama", "Live checks 1 to 10 on TinyLlama, every check and node on the CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(8L << 30), List.of(tiny.id()), 250, 1,
						"LiveChecksProbe", Map.of("backend", "cpu"), 3600, "4g"),
				new Probe("cpu.throughput.tinyllama.128", "CPU throughput, TinyLlama, 128-token prompt",
						ProbeKind.READING, QUICK_CPU, Requirements.cpu(6L << 30), List.of(tiny.id()), 60, 1,
						"ThroughputProbe", Map.of("nPrompt", "128", "gpu", "false"), 2400, tiny.heap()),
				new Probe("cpu.throughput.tinyllama.512", "CPU throughput, TinyLlama, 512-token prompt",
						ProbeKind.READING, QUICK_CPU, Requirements.cpu(6L << 30), List.of(tiny.id()), 130, 2,
						"ThroughputProbe", Map.of("nPrompt", "512", "gpu", "false"), 3600, tiny.heap()),
				new Probe("gpu.live.tinyllama", "Live checks 1 to 10 on TinyLlama, every check and node on CUDA",
						ProbeKind.CHECK, QUICK_GPU, Requirements.cuda(8L << 30), List.of(tiny.id()), 100, 1,
						"LiveChecksProbe", Map.of("backend", "cuda"), 3600, "4g"),
				new Probe("gpu.throughput.tinyllama.512", "GPU throughput, TinyLlama, 512-token prompt",
						ProbeKind.READING, QUICK_GPU, Requirements.gpu(6L << 30), List.of(tiny.id()), 15, 1,
						"ThroughputProbe", Map.of("nPrompt", "512", "gpu", "true"), 2400, tiny.heap()),
				new Probe("gpu.throughput.tinyllama.2048", "GPU throughput, TinyLlama, 2048-token prompt",
						ProbeKind.READING, QUICK_GPU, Requirements.gpu(6L << 30), List.of(tiny.id()), 20, 2,
						"ThroughputProbe", Map.of("nPrompt", "2048", "gpu", "true"), 2400, tiny.heap()),
				new Probe("gpu.residency.tinyllama", "Device-resident decode region off against on, TinyLlama",
						ProbeKind.CHECK, QUICK_GPU, Requirements.cuda(8L << 30), List.of(tiny.id()), 20, 1,
						"GpuResidencyProbe", Map.of(), 3600, "512m"),
				new Probe("gpu.packed-kquant.tinyllama.static", "Packed K-quant prefill matmul, TinyLlama, static schedule",
						ProbeKind.CHECK, QUICK_GPU, Requirements.cuda(6L << 30), List.of(tiny.id()), 20, 2,
						"PackedKquantProbe", Map.of("schedule", "static"), 2400, tiny.heap()),
				new Probe("gpu.packed-kquant.tinyllama.continuous",
						"Packed K-quant prefill matmul, TinyLlama, continuous schedule", ProbeKind.CHECK, QUICK_GPU,
						Requirements.cuda(6L << 30), List.of(tiny.id()), 80, 2, "PackedKquantProbe",
						Map.of("schedule", "continuous"), 2400, tiny.heap()),
				packedFormat("llama-3.2-1b-q4_0"), packedFormat("llama-3.2-1b-iq4_nl"), packedCopy("Q2_K"),
				packedCopy("Q3_K"), packedCopy("Q5_K"), packedCopy("Q8_0"),
				weightBudget("tinyllama-1.1b", "", QUICK_GPU, 1),
				weightBudget("llama-3.2-1b-q4_1", "Q4_1", GPU, 2),
				weightBudget("llama-3.2-1b-iq4_xs", "IQ4_XS", GPU, 2),
				new Probe("gpu.kernel-timing",
						"Longest single GPU kernels at the sweep models' shapes, 2048-token and longest windows, "
								+ "against the display-driver watchdog",
						ProbeKind.CHECK, QUICK_GPU, Requirements.cuda(4L << 30), List.of(), 10, 1,
						"GpuKernelTimingProbe", Map.of(), 900, "2g"),
				live("qwen2.5-3b", "Qwen2.5-3B", false, "16g", 24, 505),
				live("phi-3.5-mini", "Phi-3.5-mini", false, "8g", 24, 870),
				live("mistral-7b", "Mistral 7B", false, "24g", 32, 1545),
				live("qwen3-1.7b", "Qwen3-1.7B", false, "16g", 20, 605),
				live("qwen2.5-3b", "Qwen2.5-3B", true, "16g", 24, 150),
				live("phi-3.5-mini", "Phi-3.5-mini", true, "12g", 24, 210),
				live("mistral-7b", "Mistral 7B", true, "24g", 32, 305),
				live("qwen3-1.7b", "Qwen3-1.7B", true, "16g", 20, 130),
				live("llama-3.2-1b-q4_0", "Llama-3.2-1B Q4_0", false, "8g", 12, 400),
				live("llama-3.2-1b-q4_1", "Llama-3.2-1B Q4_1", false, "8g", 12, 400),
				live("llama-3.2-1b-q5_0", "Llama-3.2-1B Q5_0", false, "8g", 12, 420),
				live("llama-3.2-1b-q5_1", "Llama-3.2-1B Q5_1", false, "8g", 12, 420),
				live("llama-3.2-1b-q4_0", "Llama-3.2-1B Q4_0", true, "8g", 12, 110),
				live("llama-3.2-1b-q4_1", "Llama-3.2-1B Q4_1", true, "8g", 12, 120),
				live("llama-3.2-1b-q5_0", "Llama-3.2-1B Q5_0", true, "8g", 12, 120),
				live("llama-3.2-1b-q5_1", "Llama-3.2-1B Q5_1", true, "8g", 12, 120),
				live("llama-3.2-1b-iq1_s", "Llama-3.2-1B IQ1_S", false, "8g", 12, 430),
				live("llama-3.2-1b-iq1_m", "Llama-3.2-1B IQ1_M", false, "8g", 12, 430),
				live("llama-3.2-1b-iq2_xxs", "Llama-3.2-1B IQ2_XXS", false, "8g", 12, 430),
				live("llama-3.2-1b-iq2_xs", "Llama-3.2-1B IQ2_XS", false, "8g", 12, 430),
				live("llama-3.2-1b-iq2_m", "Llama-3.2-1B IQ2_M", false, "8g", 12, 430),
				live("llama-3.2-1b-iq3_xxs", "Llama-3.2-1B IQ3_XXS", false, "8g", 12, 430),
				live("llama-3.2-1b-iq3_s", "Llama-3.2-1B IQ3_S", false, "8g", 12, 430),
				live("llama-3.2-1b-iq4_xs", "Llama-3.2-1B IQ4_XS", false, "8g", 12, 430),
				live("llama-3.2-1b-iq4_nl", "Llama-3.2-1B IQ4_NL", false, "8g", 12, 430),
				live("llama-3.2-1b-iq4_xs", "Llama-3.2-1B IQ4_XS", true, "8g", 12, 120),
				live("llama-3.2-1b-iq4_nl", "Llama-3.2-1B IQ4_NL", true, "8g", 12, 120),
				new Probe("consistency.tinyllama",
						"Unsupported architectures refused; static batching and sessions equal single requests, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(8L << 30), List.of(tiny.id()), 95, 1,
						"ConsistencyProbe", Map.of(), 3600, "512m"),
				new Probe("gpu.consistency.tinyllama", "Static batching equals single requests, GPU", ProbeKind.CHECK,
						QUICK_GPU, Requirements.gpu(8L << 30), List.of(tiny.id()), 31, 2, "ConsistencyProbe",
						Map.of("gpu", "true"), 3600, "512m"),
				new Probe("grammar.tinyllama", "Constrained decoding over REST and the CLI, with a LoRA overlay, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(10L << 30), List.of(tiny.id()), 100, 1,
						"GrammarProbe", Map.of(), 3600, tiny.heap()),
				new Probe("sampling-fields.tinyllama",
						"logit_bias and n (several choices) in local mode and on pipeline and tensor clusters, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(14L << 30), List.of(tiny.id()), 420, 1,
						"SamplingFieldsProbe", Map.of("fanOutTiming", "true"), 3600, tiny.heap()),
				new Probe("gpu.sampling-fields.tinyllama", "Several choices (n = 4) against sequential requests, GPU",
						ProbeKind.CHECK, QUICK_GPU, Requirements.gpu(8L << 30), List.of(tiny.id()), 120, 2,
						"SamplingFieldsProbe", Map.of("gpu", "true"), 2400, tiny.heap()),
				new Probe("tools.qwen2.5-3b", "Tool calling on a ChatML model; refused on TinyLlama's template, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(12L << 30),
						List.of(ToolsProbe.CHATML_MODEL, ToolsProbe.REFUSING_MODEL), 600, 2, "ToolsProbe", Map.of(),
						5400, tiny.heap()),
				new Probe("embed.all-minilm-l6-v2",
						"Embedding model all-MiniLM-L6-v2 (bert, mean pooling): vectors against the oracle, the REST "
								+ "answers, the embed console and the CLI refusals, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(4L << 30), List.of("all-minilm-l6-v2"), 60, 2,
						"EmbeddingProbe", Map.of("modelId", "all-minilm-l6-v2", "refusals", "true"), 1200, "512m"),
				new Probe("embed.bge-small-en-v1.5",
						"Embedding model bge-small-en v1.5 (bert, CLS pooling): vectors against the oracle and the REST "
								+ "answers, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("bge-small-en-v1.5"), 30, 2,
						"EmbeddingProbe", Map.of("modelId", "bge-small-en-v1.5"), 900, "512m"),
				new Probe("embed.nomic-embed-text-v1.5",
						"Embedding model nomic-embed-text v1.5 (nomic-bert): vectors against the oracle, the REST answers "
								+ "and dimensions, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("nomic-embed-text-v1.5"), 60, 2,
						"EmbeddingProbe", Map.of("modelId", "nomic-embed-text-v1.5", "dimensions", "256"), 1200, "512m"),
				new Probe("retrieval.all-minilm-l6-v2",
						"Retrieval evaluation (juno ret-eval) with all-minilm-l6-v2 on a fixture corpus: the question check, "
								+ "the report files, the automatic mode on a code question, the exit codes, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(4L << 30), List.of("all-minilm-l6-v2"), 30, 2,
						"RetrievalProbe", Map.of(), 600, "512m"),
				new Probe("rerank.bge-reranker-base",
						"Reranker bge-reranker-base (bert, XLM-R): scores against the oracle, the order of each query, "
								+ "top_n, the REST refusals, the rerank console and the CLI refusals, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(6L << 30), List.of("bge-reranker-base"), 90, 2,
						"RerankProbe", Map.of("modelId", "bge-reranker-base", "refusals", "true"), 1500, "512m"),
				new Probe("rerank.bge-reranker-v2-m3",
						"Reranker bge-reranker-v2-m3 (bert, XLM-R, 24 layers): scores against the oracle, the order of "
								+ "each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(8L << 30), List.of("bge-reranker-v2-m3"), 120, 2,
						"RerankProbe", Map.of("modelId", "bge-reranker-v2-m3", "serverHeap", "3g"), 1800, "512m"),
				new Probe("rerank.jina-reranker-v2-base-multilingual",
						"Reranker jina-reranker-v2-base-multilingual (bert, XLM-R): scores against the oracle, the order "
								+ "of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(6L << 30), List.of("jina-reranker-v2-base-multilingual"), 60,
						2, "RerankProbe", Map.of("modelId", "jina-reranker-v2-base-multilingual"), 1200, "512m"),
				new Probe("rerank.qwen3-reranker-0.6b",
						"Reranker Qwen3-Reranker 0.6B (qwen3 decoder, yes/no head): scores against the oracle within 0.02 of "
								+ "its range, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(8L << 30), List.of("qwen3-reranker-0.6b"), 120, 2,
						"RerankProbe", Map.of("modelId", "qwen3-reranker-0.6b", "serverHeap", "3g", "maxRangeShare", "0.02"),
						1800, "512m"),
				new Probe("rerank.gte-multilingual-reranker-base",
						"Reranker gte-multilingual-reranker-base (new, RoPE; rotary metadata corrected at load): scores against "
								+ "the oracle on the file's weights, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(6L << 30), List.of("gte-multilingual-reranker-base"), 60, 2,
						"RerankProbe", Map.of("modelId", "gte-multilingual-reranker-base"), 1200, "512m"),
				new Probe("rerank.gte-reranker-modernbert-base",
						"Reranker gte-reranker-modernbert-base (modern-bert: local and global attention, BPE): scores "
								+ "against the oracle, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(6L << 30), List.of("gte-reranker-modernbert-base"), 60, 2,
						"RerankProbe", Map.of("modelId", "gte-reranker-modernbert-base"), 1200, "512m"),
				new Probe("rerank.jina-reranker-v1-tiny-en",
						"Reranker jina-reranker-v1-tiny-en (jina-bert-v2: ALiBi; the pooler from the published weights): "
								+ "scores against the oracle on the published weights, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("jina-reranker-v1-tiny-en"), 60, 2,
						"RerankProbe", Map.of("modelId", "jina-reranker-v1-tiny-en"), 1200, "512m"),
				new Probe("rerank.jina-reranker-v1-turbo-en",
						"Reranker jina-reranker-v1-turbo-en (jina-bert-v2: ALiBi; the pooler from the published weights): "
								+ "scores against the oracle on the published weights, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("jina-reranker-v1-turbo-en"), 60, 2,
						"RerankProbe", Map.of("modelId", "jina-reranker-v1-turbo-en"), 1200, "512m"),
				new Probe("rerank.ms-marco-minilm-l6-v2",
						"Reranker ms-marco-MiniLM-L6-v2 (bert, WordPiece pairs with token types; the pooler from the published "
								+ "weights): scores against the oracle, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("ms-marco-minilm-l6-v2"), 30, 2,
						"RerankProbe", Map.of("modelId", "ms-marco-minilm-l6-v2", "serverHeap", "1g"), 900, "512m"),
				new Probe("rerank.ms-marco-minilm-l12-v2",
						"Reranker ms-marco-MiniLM-L12-v2 (bert, WordPiece pairs with token types; the pooler from the published "
								+ "weights): scores against the oracle, the order of each query, top_n and the REST refusals, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30), List.of("ms-marco-minilm-l12-v2"), 30, 2,
						"RerankProbe", Map.of("modelId", "ms-marco-minilm-l12-v2", "serverHeap", "1g"), 900, "512m"),
				new Probe("context-policy.phi-3.5-mini",
						"Context shift opt-in, decode-time shift and the limit error, both schedules, CPU", ProbeKind.CHECK,
						CPU, Requirements.cpu(20L << 30), List.of("phi-3.5-mini"), 11250, 3, "ContextPolicyProbe",
						Map.of("limit", "4096", "turns", "3", "notesPerTurn", "85", "serverHeap", "16g"), 33800, "512m"),
				new Probe("gpu.context-policy.phi-3.5-mini",
						"Context shift opt-in, decode-time shift and the limit error, both schedules, GPU", ProbeKind.CHECK,
						GPU, Requirements.gpu(20L << 30), List.of("phi-3.5-mini"), 260, 2, "ContextPolicyProbe",
						Map.of("limit", "4096", "turns", "3", "notesPerTurn", "85", "gpu", "true", "serverHeap", "16g"), 5400,
						"512m"),
				new Probe("long-prompt.tinyllama", "Prompts of 128, 512 and 2048 tokens, both schedules, CPU",
						ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(8L << 30), List.of(tiny.id()), 630, 1,
						"LongPromptProbe", Map.of("serverHeap", "4g"), 3600, "512m"),
				new Probe("long-prompt.mistral-7b", "Prompts of 128, 512 and 2048 tokens, both schedules, CPU",
						ProbeKind.CHECK, CPU, Requirements.cpu(12L << 30), List.of("mistral-7b"), 3855, 2,
						"LongPromptProbe", Map.of("serverHeap", "8g"), 11600, "512m"),
				new Probe("gpu.long-prompt.tinyllama", "Prompts of 128, 512 and 2048 tokens, both schedules, GPU",
						ProbeKind.CHECK, QUICK_GPU, Requirements.gpu(8L << 30), List.of(tiny.id()), 90, 1,
						"LongPromptProbe", Map.of("gpu", "true", "serverHeap", "4g"), 3600, "512m"),
				new Probe("gpu.long-prompt.mistral-7b", "Prompts of 128, 512 and 2048 tokens, both schedules, GPU",
						ProbeKind.CHECK, GPU, Requirements.gpu(12L << 30), List.of("mistral-7b"), 95, 2,
						"LongPromptProbe", Map.of("gpu", "true", "serverHeap", "8g"), 5400, "512m"),
				hotPath("tinyllama-1.1b", QUICK_CPU, "4g", 8, 120, 1),
				hotPath("qwen2.5-3b", CPU, "6g", 10, 255, 2),
				hotPath("phi-3.5-mini", CPU, "6g", 10, 330, 2),
				hotPath("mistral-7b", CPU, "9g", 14, 580, 2),
				new Probe("tokenizer.parity",
						"Token ids of 66 texts against the ids each model was trained on, seven vocabularies; no weights loaded",
						ProbeKind.CHECK, CPU, Requirements.cpu(4L << 30),
						List.of("tinyllama-1.1b", "qwen2.5-3b", "phi-3.5-mini", "mistral-7b", "llama-3.2-1b-q4_0", "moondream2",
								"tinyllama-1.1b-f16"),
						20, 2, "TokenizerParityProbe", Map.of(), 900, "2g"),
				new Probe("tokenizer.encode-time",
						"Time to tokenize 2048 and 8192 words, and a chat of many turns; no weights loaded",
						ProbeKind.READING, CPU, Requirements.cpu(4L << 30),
						List.of("tinyllama-1.1b", "phi-3.5-mini", "mistral-7b", "llama-3.2-1b-q4_0"), 15, 2, "EncodeTimeProbe",
						Map.of("words", "2048,8192"), 900, "2g"),
				quality("tinyllama-1.1b", QUICK_CPU, 460, 1),
				quality("qwen2.5-3b", CPU, 1430, 2),
				quality("phi-3.5-mini", CPU, 4170, 2),
				quality("mistral-7b", CPU, 2840, 2),
				quality("llama-3.2-1b-q4_0", CPU, 700, 2),
				quality("llama-3.2-1b-q4_1", CPU, 700, 2),
				quality("llama-3.2-1b-q5_0", CPU, 750, 2),
				quality("llama-3.2-1b-q5_1", CPU, 750, 2),
				gpuQuality("llama-3.2-1b-q4_0", 760, 2),
				gpuQuality("llama-3.2-1b-q4_1", 760, 2),
				gpuQuality("llama-3.2-1b-q5_0", 810, 2),
				gpuQuality("llama-3.2-1b-q5_1", 810, 2),
				gpuQuality("llama-3.2-1b-iq4_xs", 810, 2),
				gpuQuality("llama-3.2-1b-iq4_nl", 810, 2),
				kvQuality("tinyllama-1.1b", CPU, 400, 2),
				kvQuality("qwen2.5-3b", CPU, 1300, 2),
				kvQuality("phi-3.5-mini", CPU, 3800, 3),
				kvQuality("mistral-7b", CPU, 2600, 2),
				gpuKvQuality("tinyllama-1.1b", 26, 2),
				gpuKvQuality("qwen2.5-3b", 46, 2),
				gpuKvQuality("phi-3.5-mini", 148, 2),
				gpuKvQuality("mistral-7b", 60, 2),
				gpuKvPrefill("tinyllama-1.1b", 28, 2),
				gpuKvPrefill("qwen2.5-3b", 52, 2),
				gpuKvPrefill("phi-3.5-mini", 73, 2),
				gpuKvPrefill("mistral-7b", 100, 2),
				gpuKvFootprint("tinyllama-1.1b", 20, 2),
				gpuKvFootprint("qwen2.5-3b", 35, 2),
				gpuKvFootprint("phi-3.5-mini", 45, 2),
				gpuKvFootprint("mistral-7b", 60, 2),
				new Probe("quantize.tinyllama-1.1b",
						"./juno quantize from F16 to each format it writes, mean NLL against the source, CPU, "
								+ KitModels.byId("tinyllama-1.1b-f16").title(),
						ProbeKind.CHECK, CPU, Requirements.cpu(12L << 30), List.of("tinyllama-1.1b-f16"), 7300, 3,
						"QuantizeProbe", Map.of("childHeap", "6g"), 21900, "512m"),
				bf16Weights("bf16-weights.tinyllama-1.1b", "cpu", 256, CPU, Requirements.cpu(12L << 30), 300),
				bf16Weights("gpu.bf16-weights.tinyllama-1.1b", "gpu", 2048, GPU, Requirements.cuda(12L << 30), 90),
				mappedLoad("tinyllama-1.1b", QUICK_CPU, 4, 40, 2),
				mappedLoad("qwen2.5-3b", CPU, 8, 90, 2),
				mappedLoad("phi-3.5-mini", CPU, 8, 100, 2),
				mappedLoad("mistral-7b", CPU, 14, 200, 2),
				sessionSaveRestore("tinyllama-1.1b", CPU, 120, 2),
				sessionSaveRestore("tinyllama-1.1b", GPU, 40, 2),
				throughput("tinyllama-1.1b", 2048, false, CPU, 6, 465, 2),
				throughput("tinyllama-1.1b", 128, true, GPU, 6, 10, 2),
				throughput("qwen2.5-3b", 128, false, CPU, 8, 150, 2),
				throughput("qwen2.5-3b", 512, false, CPU, 8, 345, 2),
				throughput("qwen2.5-3b", 2048, false, CPU, 8, 1180, 3),
				throughput("phi-3.5-mini", 128, false, CPU, 10, 195, 2),
				throughput("phi-3.5-mini", 512, false, CPU, 10, 440, 2),
				throughput("phi-3.5-mini", 2048, false, CPU, 16, 2000, 3, "12g"),
				throughput("mistral-7b", 128, false, CPU, 14, 315, 2),
				throughput("mistral-7b", 512, false, CPU, 14, 750, 2),
				throughput("mistral-7b", 2048, false, CPU, 14, 2795, 3),
				throughput("qwen2.5-3b", 128, true, GPU, 8, 20, 2),
				throughput("qwen2.5-3b", 512, true, GPU, 8, 25, 2),
				throughput("qwen2.5-3b", 2048, true, GPU, 8, 35, 2),
				throughput("phi-3.5-mini", 128, true, GPU, 10, 15, 2),
				throughput("phi-3.5-mini", 512, true, GPU, 10, 20, 2),
				throughput("phi-3.5-mini", 2048, true, GPU, 16, 40, 2, "12g"),
				throughput("mistral-7b", 128, true, GPU, 14, 25, 2),
				throughput("mistral-7b", 512, true, GPU, 14, 25, 2),
				throughput("mistral-7b", 2048, true, GPU, 14, 50, 2),
				schedule("parallel", PARALLEL_TITLE, ProbeKind.READING, "ParallelProbe", false, 890),
				schedule("parallel", PARALLEL_TITLE, ProbeKind.READING, "ParallelProbe", true, 140),
				schedule("schedule", SCHEDULE_TITLE, ProbeKind.CHECK, "ScheduleProbe", false, 315),
				schedule("schedule", SCHEDULE_TITLE, ProbeKind.CHECK, "ScheduleProbe", true, 60),
				schedule("mixed-prefill", MIXED_TITLE, ProbeKind.CHECK, "MixedPrefillProbe", false, 55),
				schedule("mixed-prefill", MIXED_TITLE, ProbeKind.CHECK, "MixedPrefillProbe", true, 25),
				schedule("prefill-batch", PREFILL_BATCH_TITLE, ProbeKind.READING, "PrefillBatchProbe", false, 260),
				schedule("prefill-batch", PREFILL_BATCH_TITLE, ProbeKind.READING, "PrefillBatchProbe", true, 70),
				new Probe("lora.tinyllama", LORA_TITLE + ", the adapter profile and --lora-serve, CPU", ProbeKind.CHECK, CPU, Requirements.cpu(10L << 30),
						List.of(tiny.id(), "all-minilm-l6-v2"), 805, 2, "LoraProbe",
						Map.of("serverHeap", "4g", "profileModel", "all-minilm-l6-v2", "serve", "true"), 5400, "4g"),
				new Probe("gpu.lora.tinyllama", LORA_TITLE + ", GPU", ProbeKind.CHECK, GPU, Requirements.gpu(10L << 30),
						List.of(tiny.id()), 70, 2, "LoraProbe", Map.of("gpu", "true", "serverHeap", "4g"), 3600, "4g"),
				new Probe("vision.moondream2", VISION_TITLE + ", CPU at two thread counts", ProbeKind.CHECK, CPU,
						Requirements.cpu(10L << 30), List.of("moondream2"), 1080, 2, "VisionProbe",
						Map.of("serverHeap", KitModels.byId("moondream2").heap()), 5400, "512m"),
				new Probe("vision.content.moondream2",
						"Image to text, moondream2: the family-breakfast photo's child and fruit named in the caption, "
								+ "prefill in 32-token windows and in one window",
						ProbeKind.CHECK, CPU, Requirements.cpu(10L << 30), List.of("moondream2"), 240, 1,
						"VisionContentProbe", Map.of("serverHeap", KitModels.byId("moondream2").heap()), 3600,
						"512m"),
				new Probe("gpu.vision.moondream2", VISION_TITLE + ", GPU", ProbeKind.CHECK, GPU, Requirements.gpu(10L << 30),
						List.of("moondream2"), 430, 2, "VisionProbe",
						Map.of("gpu", "true", "serverHeap", KitModels.byId("moondream2").heap()), 3600, "512m"),
				new Probe("launcher.tinyllama", "The juno launcher: local mode with --api-port answers and exits cleanly; "
						+ "the LoRA grammar warning", ProbeKind.CHECK, QUICK_CPU, Requirements.cpu(6L << 30),
						List.of(tiny.id()), 15, 1, "LauncherProbe", Map.of("serverHeap", "4g"), 1800, "512m"),
				new Probe("store.tinyllama", "Juno's model store over REST: lists Juno's models and sees the default "
						+ "model the kit verified in the shared model directory", ProbeKind.CHECK, QUICK_CPU,
						Requirements.cpu(1L << 30), List.of(tiny.id()), 3, 1, "StoreProbe", Map.of(), 300, "512m"),
				new Probe("cpu.unit-tests", "Unit tests outside the GPU groups, the unit-test modules", ProbeKind.CHECK,
						CPU, Requirements.cpu(8L << 30), List.of(), 2200, 1, "UnitTestsProbe",
						Map.of("excludedGroups", "gpu,rocm", "modules", UNIT_TEST_MODULES), 6600, "512m"),
				new Probe("gpu.unit-tests", "Unit tests tagged gpu, node module and what it needs", ProbeKind.CHECK, GPU,
						Requirements.cuda(4L << 30), List.of(), 1450, 1, "UnitTestsProbe",
						Map.of("groups", "gpu", "modules", "node"), 5400, "512m"),
				new Probe("rocm.unit-tests", "Unit tests tagged rocm, node module and what it needs", ProbeKind.CHECK, GPU,
						Requirements.rocm(4L << 30), List.of(), 1450, 1, "UnitTestsProbe",
						Map.of("groups", "rocm", "modules", "node"), 5400, "512m"));
	}

	/**
	 * Live checks 1 to 10 on one more model family. On the CPU, checks 9 and 10 hold the weights and a dense KV
	 * sized to the model's whole context on the heap, hence the heaps; {@code ramGiB} covers the larger of
	 * that heap and the three forked nodes' heaps.
	 */
	private static Probe live(String modelId, String name, boolean cuda, String heap, int ramGiB, int cost) {
		String backend = cuda ? "cuda" : "cpu";
		String prefix = cuda ? "gpu" : "cpu";
		return new Probe(prefix + ".live." + modelId, "Live checks 1 to 10 on " + name + ", every check and node on "
				+ (cuda ? "CUDA" : "the CPU"), ProbeKind.CHECK, cuda ? GPU : CPU,
				cuda ? Requirements.cuda((long) ramGiB << 30) : Requirements.cpu((long) ramGiB << 30),
				List.of(modelId), cost, 2, "LiveChecksProbe", Map.of("backend", backend), 7200, heap);
	}

	/** The packed-weight smoke on a file whose format is not a K-quant. */
	private static Probe packedFormat(String modelId) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.packed-kquant." + modelId, "Packed prefill and decode matmul, " + m.title(), ProbeKind.CHECK, GPU,
				Requirements.cuda(6L << 30), List.of(modelId), 20, 2, "PackedKquantProbe",
				Map.of("schedule", "static", "nGen", "64"), 2400, m.heap());
	}

	/** The same on a copy of TinyLlama F16 that Juno quantizes to {@code type}, a format no text model of the list has. */
	private static Probe packedCopy(String type) {
		SupportedModel m = KitModels.byId("tinyllama-1.1b-f16");
		return new Probe("gpu.packed-kquant.tinyllama-1.1b-" + type.toLowerCase(java.util.Locale.ROOT),
				"Packed prefill and decode matmul, TinyLlama 1.1B quantized to " + type, ProbeKind.CHECK, GPU,
				Requirements.cuda(12L << 30), List.of(m.id()), 25, 2, "PackedFormatProbe",
				Map.of("type", type, "childHeap", "6g", "schedule", "static", "nGen", "64"), 3600, "4g");
	}

	/**
	 * The device memory a weight upload announces against what the driver then says this process holds;
	 * {@code expanded} names the format of the file that has no packed kernel, empty for a packed file.
	 */
	private static Probe weightBudget(String modelId, String expanded, Set<String> suites, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.weight-budget." + modelId, "Device memory budget of the weights against the memory held, "
				+ (expanded.isEmpty() ? "packed weights, " : "expanded weights announced, ") + m.title(), ProbeKind.CHECK,
				suites, Requirements.cuda(6L << 30), List.of(modelId), 15, priority, "WeightBudgetProbe",
				Map.of("expanded", expanded), 600, m.heap());
	}

	/** The CPU hot-path smoke on one model, at 4 threads and at every processor; heaps as the smoke sets them. */
	private static Probe hotPath(String modelId, Set<String> suites, String heap, int ramGiB, int cost, int priority) {
		return new Probe("cpu.hot-path." + modelId, "CPU decode and a 512-token prompt at two thread counts, "
				+ KitModels.byId(modelId).title(), ProbeKind.CHECK, suites, Requirements.cpu((long) ramGiB << 30),
				List.of(modelId), cost, priority, "CpuHotPathProbe", Map.of("serverHeap", heap), 3600, "512m");
	}

	/** Mean NLL over the quality text on one model, integer and float-activation kernels, CPU. */
	private static Probe quality(String modelId, Set<String> suites, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("quality." + modelId, "Mean NLL over 2048 tokens, integer and float-activation kernels, "
				+ m.title(), ProbeKind.CHECK, suites, Requirements.cpu(8L << 30), List.of(modelId), cost, priority,
				"QualityProbe", Map.of("childHeap", m.heap()), Math.max(7200, 3 * cost), "512m");
	}

	/** TinyLlama F16 against a copy of it in BF16, mean NLL over the start of the quality text on one device. */
	private static Probe bf16Weights(String id, String device, int tokens, Set<String> suites, Requirements req,
			int cost) {
		SupportedModel m = KitModels.byId("tinyllama-1.1b-f16");
		return new Probe(id, "BF16 weights against F16, mean NLL over " + tokens + " tokens, "
				+ (device.equals("gpu") ? "CUDA, " : "CPU, ") + m.title(), ProbeKind.CHECK, suites, req,
				List.of("tinyllama-1.1b-f16"), cost, 2, "Bf16WeightsProbe",
				Map.of("childHeap", "6g", "device", device, "tokens", String.valueOf(tokens)), 7200, "512m");
	}

	/**
	 * Mean NLL over the quality text on one model with the handler on CUDA (weights as {@code --mmq auto} uploads
	 * them) against the CPU float-activation kernels; {@code cost} covers both runs, most of it the CPU one.
	 */
	private static Probe gpuQuality(String modelId, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.quality." + modelId, "Mean NLL over 2048 tokens, CUDA against the CPU float-activation "
				+ "kernels, " + m.title(), ProbeKind.CHECK, GPU, Requirements.gpu(8L << 30), List.of(modelId), cost,
				priority, "GpuQualityProbe", Map.of("childHeap", m.heap()), Math.max(7200, 3 * cost), "512m");
	}

	/** Mean NLL over the quality text on one model, q8_0 keys with q4_0 values against an f16 host KV, CPU. */
	private static Probe kvQuality(String modelId, Set<String> suites, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("kv-quality." + modelId, "Mean NLL over 2048 tokens, q8_0 K and q4_0 V host KV against f16 host KV, "
				+ m.title(), ProbeKind.CHECK, suites, Requirements.cpu(8L << 30), List.of(modelId), cost, priority,
				"KvQualityProbe", Map.of("childHeap", m.heap()), Math.max(7200, 3 * cost), "512m");
	}

	/**
	 * Mean NLL over the quality text on one model with the handler on the GPU, {@code q8_0} and {@code q8_0} keys with
	 * {@code q4_0} values against an {@code f16} KV, so GPU attention reads each device KV format.
	 */
	private static Probe gpuKvQuality(String modelId, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.kv-quality." + modelId,
				"Mean NLL over 2048 tokens, q8_0 and q8_0 K / q4_0 V device KV against f16 device KV, " + m.title(),
				ProbeKind.CHECK, GPU, Requirements.gpu(8L << 30), List.of(modelId), cost, priority, "GpuKvQualityProbe",
				Map.of("childHeap", m.heap()), Math.max(3600, 3 * cost), "512m");
	}

	/**
	 * Prefill time of the 2048-token prompt with the handler on the GPU, {@code q8_0} device KV against {@code f16}, in
	 * one window and in 128-token windows: the quantized device KV's prefill bar, as a reading.
	 */
	private static Probe gpuKvPrefill(String modelId, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.kv-prefill." + modelId,
				"Prefill time of 2048 tokens, q8_0 device KV against f16, one window and 128-token windows, "
						+ m.title(),
				ProbeKind.READING, GPU, Requirements.gpu(8L << 30), List.of(modelId), cost, priority, "GpuKvPrefillProbe",
				Map.of("childHeap", m.heap()), Math.max(3600, 3 * cost), "512m");
	}

	/**
	 * A session saved after its first turn and restored in a new JVM continues with the second turn the uninterrupted
	 * session gives, served from the restored KV, at {@code f16} and {@code q8_0} host KV: a check, CPU or CUDA.
	 */
	private static Probe sessionSaveRestore(String modelId, Set<String> suites, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		boolean gpu = suites == GPU;
		return new Probe((gpu ? "gpu." : "") + "session.save-restore." + modelId,
				"A session saved after its first turn and restored in a new JVM gives the uninterrupted second turn, f16"
						+ " and q8_0 KV, " + m.title(),
				ProbeKind.CHECK, suites, gpu ? Requirements.gpu(8L << 30) : Requirements.cpu(8L << 30), List.of(modelId),
				cost, priority, "SessionProbe", Map.of("childHeap", m.heap(), "gpu", String.valueOf(gpu)),
				Math.max(3600, 3 * cost), "512m");
	}

	/**
	 * The host KV one 2048-token request with 64 generated tokens holds, the handler on the GPU at the default KV, and
	 * the live heap after load and with the request held, in a 12 GiB maximum heap: a reading.
	 */
	private static Probe gpuKvFootprint(String modelId, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("gpu.kv-footprint." + modelId,
				"Host KV and live heap of one 2048-token request with 64 generated tokens, f16 KV, " + m.title(),
				ProbeKind.READING, GPU, Requirements.gpu(16L << 30), List.of(modelId), cost, priority,
				"KvFootprintProbe", Map.of("childHeap", "12g"), Math.max(3600, 3 * cost), "512m");
	}

	/**
	 * Load time, first-token time and memory with the weights read into memory and then mapped from the file
	 * ({@code --mmap-weights off} and {@code on}), CPU backend: a reading; different greedy tokens fail it.
	 */
	private static Probe mappedLoad(String modelId, Set<String> suites, int ramGiB, int cost, int priority) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe("cpu.mapped-load." + modelId,
				"Load time and memory with weights read into memory and mapped from the file, CPU, " + m.title(),
				ProbeKind.READING, suites, Requirements.cpu((long) ramGiB << 30), List.of(modelId), cost, priority,
				"MappedLoadProbe", Map.of("childHeap", m.heap() != null ? m.heap() : "8g"), Math.max(1800, 3 * cost),
				"512m");
	}

	/** The throughput harness's two lanes, prefill at {@code nPrompt} and generation, on one model and backend. */
	private static Probe throughput(String modelId, int nPrompt, boolean gpu, Set<String> suites, int ramGiB, int cost,
			int priority) {
		return throughput(modelId, nPrompt, gpu, suites, ramGiB, cost, priority, KitModels.byId(modelId).heap());
	}

	/** With a heap other than the model's, where the prompt's KV outgrows it. */
	private static Probe throughput(String modelId, int nPrompt, boolean gpu, Set<String> suites, int ramGiB, int cost,
			int priority, String heap) {
		SupportedModel m = KitModels.byId(modelId);
		return new Probe((gpu ? "gpu" : "cpu") + ".throughput." + modelId + "." + nPrompt,
				(gpu ? "GPU" : "CPU") + " throughput, " + m.title() + ", " + nPrompt + "-token prompt", ProbeKind.READING,
				suites, gpu ? Requirements.gpu((long) ramGiB << 30) : Requirements.cpu((long) ramGiB << 30),
				List.of(modelId), cost, priority, "ThroughputProbe",
				Map.of("nPrompt", String.valueOf(nPrompt), "gpu", String.valueOf(gpu)), Math.max(5400, 3 * cost), heap);
	}

	private static final String PARALLEL_TITLE = "--parallel 1 against 8 over 8 concurrent clients";
	private static final String SCHEDULE_TITLE = "Static against continuous schedule: blocking, streamed, prefix-cache "
			+ "session";
	private static final String MIXED_TITLE = "Mixed chunked prefill against prefill at admission, continuous schedule";
	private static final String PREFILL_BATCH_TITLE = "Prefill throughput at --prefill-batch 1 and 32";
	private static final String VISION_TITLE = "Image to text, moondream2: latency, decode t/s, the one-sentence "
			+ "caption";
	private static final String LORA_TITLE = "LoRA name recall: train to the loss target, --lora-play, merge and "
			+ "reload, TinyLlama";

	/** One of the schedule scripts' workloads on TinyLlama, through the launcher; GPU entries in the GPU suite. */
	private static Probe schedule(String name, String title, ProbeKind kind, String mainClass, boolean gpu, int cost) {
		return new Probe((gpu ? "gpu." : "") + name + ".tinyllama", title + ", TinyLlama, " + (gpu ? "GPU" : "CPU"), kind,
				gpu ? GPU : CPU, gpu ? Requirements.gpu(8L << 30) : Requirements.cpu(8L << 30), List.of("tinyllama-1.1b"),
				cost, 2, mainClass, gpu ? Map.of("gpu", "true", "serverHeap", "4g") : Map.of("serverHeap", "4g"), 5400,
				"512m");
	}

	static Probe byId(String id) {
		for (Probe p : all())
			if (p.id().equals(id))
				return p;
		throw new IllegalArgumentException("no probe " + id);
	}
}
