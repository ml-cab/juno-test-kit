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
import java.nio.file.Path;
import java.util.List;

import cab.ml.juno.player.models.ModelCatalog;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;

/**
 * The kit's list of supported models, {@code models.json} beside this class: the six models the probes of
 * {@code --suite all} run on and the three embedding models of the embedding probes, each with the probe JVM's heap. The hashes are those of the reference host's files,
 * matched against the repository's published LFS hashes, so a tester's download is byte-identical to the file the
 * reference run used. Reading the list, the model directory and downloads are Juno's ({@link ModelStore}).
 */
final class KitModels {

	static final ModelCatalog CATALOG = ModelCatalog.resource(KitModels.class, ModelCatalog.RESOURCE);

	private KitModels() {
	}

	/** Every supported model, in list order. */
	static List<SupportedModel> all() {
		return CATALOG.models();
	}

	/** The default model: TinyLlama 1.1B Chat Q4_K_M. */
	static SupportedModel defaultModel() {
		return CATALOG.defaultModelEntry();
	}

	static SupportedModel byId(String id) {
		return CATALOG.byId(id);
	}

	/**
	 * The kit's list in {@code cacheDir}, downloading over HTTPS.
	 *
	 * @param modelsDir looked in first, never written; {@code null} for none
	 */
	static ModelStore store(Path modelsDir, Path cacheDir) throws IOException {
		return new ModelStore(cacheDir, modelsDir == null ? List.of() : List.of(modelsDir), CATALOG,
				ModelStore.hubFetchers(cacheDir));
	}
}
