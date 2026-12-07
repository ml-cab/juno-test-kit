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


import java.util.List;

/**
 * A supported model: an ungated file in a {@link ModelRepository}, pinned to a commit and a SHA-256. The hashes
 * are those of the reference host's files, matched against the repository's published LFS hashes, so a
 * tester's download is byte-identical to the file the reference run used. The list is {@link ModelCatalog}'s
 * {@code models.json}.
 *
 * @param repository the id of the {@link ModelRepository} the file is checked out of
 * @param heap       the probe JVM's heap for this model, as the throughput harness fixes it
 */
record CatalogModel(String id, String title, String repository, String repo, String revision, String file,
		long bytes, String sha256, String heap) {

	/** Every supported model, in catalog order (a method, not a constant: the catalog builds these records). */
	static List<CatalogModel> all() {
		return ModelCatalog.BUNDLED.models();
	}

	/** The default model: TinyLlama 1.1B Chat Q4_K_M. */
	static CatalogModel defaultModel() {
		return ModelCatalog.BUNDLED.defaultModelEntry();
	}

	static CatalogModel byId(String id) {
		return ModelCatalog.BUNDLED.byId(id);
	}
}
