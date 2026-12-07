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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;

/**
 * The content of {@code verified.json} in the model directory, shared by the kit and the juno-cookbook tests:
 * <ul>
 * <li>{@code defaultRepository}, {@code defaultModel}: the catalog's defaults;</li>
 * <li>{@code repositories}: id to title and URL;</li>
 * <li>{@code models}: every supported model by id, with its repository, file, size, SHA-256 and checkout
 * URL;</li>
 * <li>{@code files}: every local file hashed so far, by absolute path, with the size and modification time it
 * was hashed at, so a file is hashed once.</li>
 * </ul>
 * A supported model is verified on this machine when a {@code files} entry of its file name carries its
 * SHA-256. Writers merge: models another catalog listed stay, the writer's own entries win. The earlier format
 * (only the {@code files} map, at the top level) is read as {@code files}.
 */
record VerifiedModels(String defaultRepository, String defaultModel, Map<String, Repository> repositories,
		Map<String, Model> models, Map<String, Verified> files) {

	static final String FILE = "verified.json";

	record Repository(String title, String url) {
	}

	record Model(String repository, String file, long size, String sha256, String checkout) {
	}

	record Verified(long size, long modifiedMillis, String sha256) {
	}

	VerifiedModels {
		repositories = repositories == null ? new LinkedHashMap<>() : new LinkedHashMap<>(repositories);
		models = models == null ? new LinkedHashMap<>() : new LinkedHashMap<>(models);
		files = files == null ? new LinkedHashMap<>() : new LinkedHashMap<>(files);
	}

	/** The file in {@code dir}, or an empty one when there is none. */
	static VerifiedModels read(Path dir) throws IOException {
		Path f = dir.resolve(FILE);
		if (!Files.isRegularFile(f))
			return new VerifiedModels(null, null, null, null, null);
		JsonNode root = Json.MAPPER.readTree(f.toFile());
		if (root == null || !root.isObject())
			return new VerifiedModels(null, null, null, null, null);
		if (root.has("files") || root.has("models"))
			return Json.MAPPER.treeToValue(root, VerifiedModels.class);
		Map<String, Verified> legacy = new LinkedHashMap<>();
		for (Iterator<Map.Entry<String, JsonNode>> it = root.fields(); it.hasNext();) {
			Map.Entry<String, JsonNode> e = it.next();
			legacy.put(e.getKey(), Json.MAPPER.treeToValue(e.getValue(), Verified.class));
		}
		return new VerifiedModels(null, null, null, null, legacy);
	}

	/** This content with {@code catalog}'s defaults, repositories and models merged in. */
	VerifiedModels withCatalog(ModelCatalog catalog) {
		Map<String, Repository> repos = new LinkedHashMap<>(repositories);
		for (ModelRepository r : catalog.repositories())
			repos.put(r.id(), new Repository(r.title(), r.url()));
		Map<String, Model> ms = new LinkedHashMap<>(models);
		for (CatalogModel m : catalog.models())
			ms.put(m.id(), new Model(m.repository(), m.file(), m.bytes(), m.sha256(), catalog.checkout(m)));
		return new VerifiedModels(catalog.defaultRepository(), catalog.defaultModel(), repos, ms, files);
	}

	void write(Path dir) throws IOException {
		Files.createDirectories(dir);
		Json.write(dir.resolve(FILE), this);
	}
}
