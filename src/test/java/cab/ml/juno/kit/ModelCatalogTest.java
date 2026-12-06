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
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

/** The bundled supported-model list, its repositories and defaults, and the rules a catalog must meet. */
class ModelCatalogTest {

	private static final ModelCatalog C = ModelCatalog.BUNDLED;

	@Test
	void theDefaultsAreHuggingFaceAndTinyLlama() {
		assertThat(C.defaultRepository()).isEqualTo("HF");
		assertThat(C.repository("HF").url()).isEqualTo("https://huggingface.co");
		assertThat(CatalogModel.defaultModel().file()).isEqualTo("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
		assertThat(CatalogModel.defaultModel().repository()).isEqualTo("HF");
	}

	@Test
	void everySupportedModelHasAPinnedHuggingFaceCheckout() {
		assertThat(CatalogModel.all()).hasSize(6);
		for (CatalogModel m : CatalogModel.all())
			assertThat(C.checkout(m)).as(m.id())
					.matches("https://huggingface\\.co/[\\w.-]+/[\\w.-]+/resolve/[0-9a-f]{40}/[\\w.-]+\\.(gguf|llamafile)")
					.endsWith("/" + m.file());
	}

	@Test
	void theDefaultModelsCheckoutIsTheKnownHubUrl() {
		assertThat(C.checkout(CatalogModel.defaultModel())).isEqualTo("https://huggingface.co/TheBloke/"
				+ "TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/52e7645ba7c309695bec7ac98f4f005b139cf465/"
				+ "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
	}

	@Test
	void aModelOfAnUnlistedRepositoryIsRejected() {
		CatalogModel m = new CatalogModel("x", "x", "NOPE", "a/b", "abc", "x.gguf", 1, "0".repeat(64), "1g");
		assertThatThrownBy(() -> new ModelCatalog("HF", "x",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("unknown repository NOPE");
	}

	@Test
	void aDefaultModelThatIsNotListedIsRejected() {
		CatalogModel m = new CatalogModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "0".repeat(64), "1g");
		assertThatThrownBy(() -> new ModelCatalog("HF", "y",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("default model y");
	}

	@Test
	void aShaThatIsNotSixtyFourHexDigitsIsRejected() {
		CatalogModel m = new CatalogModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "abc", "1g");
		assertThatThrownBy(() -> new ModelCatalog("HF", "x",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("sha256");
	}
}
