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

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;

import cab.ml.juno.player.models.ModelCatalog;
import cab.ml.juno.player.models.SupportedModel;

class KitModelsTest {

	@Test
	void theKitListIsTheSuiteModelsTheBlockAndIqFormatFilesTheQuantizeSourceTheEmbeddingModelsAndTheRerankersWithTinyLlamaAsDefault() {
		assertThat(KitModels.all()).extracting(SupportedModel::id).containsExactly("tinyllama-1.1b", "qwen2.5-3b",
				"phi-3.5-mini", "mistral-7b", "qwen3-1.7b", "llama-3.2-1b-q4_0", "llama-3.2-1b-q4_1", "llama-3.2-1b-q5_0",
				"llama-3.2-1b-q5_1", "llama-3.2-1b-iq1_s", "llama-3.2-1b-iq1_m", "llama-3.2-1b-iq2_xxs", "llama-3.2-1b-iq2_xs",
				"llama-3.2-1b-iq2_m", "llama-3.2-1b-iq3_xxs", "llama-3.2-1b-iq3_s", "llama-3.2-1b-iq4_xs",
				"llama-3.2-1b-iq4_nl", "tinyllama-1.1b-f16", "moondream2", "nomic-embed-text-v1.5", "bge-small-en-v1.5",
				"all-minilm-l6-v2", "bge-reranker-base", "bge-reranker-v2-m3", "jina-reranker-v2-base-multilingual",
				"qwen3-reranker-0.6b", "gte-multilingual-reranker-base",
				"gte-reranker-modernbert-base", "jina-reranker-v1-tiny-en", "jina-reranker-v1-turbo-en",
				"ms-marco-minilm-l6-v2", "ms-marco-minilm-l12-v2");
		assertThat(KitModels.defaultModel().id()).isEqualTo("tinyllama-1.1b");
	}

	@Test
	void everyKitModelHasAProbeHeapAndAPinnedHubCheckout() {
		for (SupportedModel m : KitModels.all()) {
			assertThat(m.heap()).as(m.id()).matches("\\d+[gm]");
			assertThat(KitModels.CATALOG.checkout(m)).as(m.id())
					.matches("https://huggingface\\.co/[\\w.-]+/[\\w.-]+/resolve/[0-9a-f]{40}/[\\w.-]+\\.(gguf|llamafile)");
		}
	}

	/** Juno's own list (default, vision and embedding models) is in the kit's list, pinned identically. */
	@Test
	void junosOwnListIsASubsetOfTheKitListWithTheSamePins() {
		for (SupportedModel j : ModelCatalog.bundled().models())
			assertThat(KitModels.byId(j.id())).isEqualTo(j);
	}
}
