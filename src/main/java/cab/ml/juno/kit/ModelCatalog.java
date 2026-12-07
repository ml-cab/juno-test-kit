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
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * The supported models, the model repositories they come from, the default repository and the default model,
 * read from {@code models.json} beside this class. Every supported model names its repository and is pinned
 * to a commit, a size and a SHA-256. The juno-cookbook project carries the same catalog: change both together.
 */
record ModelCatalog(String defaultRepository, String defaultModel, List<ModelRepository> repositories,
		List<CatalogModel> models) {

	static final String RESOURCE = "models.json";

	private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");

	/** The catalog shipped with the kit. */
	static final ModelCatalog BUNDLED = load();

	ModelCatalog {
		repositories = List.copyOf(repositories);
		models = List.copyOf(models);
		Set<String> repoIds = new HashSet<>();
		for (ModelRepository r : repositories)
			if (!repoIds.add(r.id()))
				throw new IllegalArgumentException("model repository " + r.id() + " is listed twice");
		if (!repoIds.contains(defaultRepository))
			throw new IllegalArgumentException("default repository " + defaultRepository + " is not listed");
		Set<String> ids = new HashSet<>();
		for (CatalogModel m : models) {
			if (!ids.add(m.id()))
				throw new IllegalArgumentException("model " + m.id() + " is listed twice");
			if (!repoIds.contains(m.repository()))
				throw new IllegalArgumentException("model " + m.id() + ": unknown repository " + m.repository());
			if (m.sha256() == null || !SHA256.matcher(m.sha256()).matches())
				throw new IllegalArgumentException("model " + m.id() + ": sha256 must be 64 lower-case hex digits");
			if (m.bytes() <= 0 || m.revision() == null || m.revision().isBlank())
				throw new IllegalArgumentException("model " + m.id() + ": needs a size and a pinned revision");
		}
		if (!ids.contains(defaultModel))
			throw new IllegalArgumentException("default model " + defaultModel + " is not listed");
	}

	CatalogModel byId(String id) {
		for (CatalogModel m : models)
			if (m.id().equals(id))
				return m;
		throw new IllegalArgumentException("no catalog model " + id);
	}

	ModelRepository repository(String id) {
		for (ModelRepository r : repositories)
			if (r.id().equals(id))
				return r;
		throw new IllegalArgumentException("no model repository " + id);
	}

	/** The model a run or a test uses when none is named. */
	CatalogModel defaultModelEntry() {
		return byId(defaultModel);
	}

	/** Where {@code m} is downloaded from: its repository's checkout URL. */
	String checkout(CatalogModel m) {
		return repository(m.repository()).checkout(m);
	}

	private static ModelCatalog load() {
		try (InputStream in = ModelCatalog.class.getResourceAsStream(RESOURCE)) {
			if (in == null)
				throw new IllegalStateException(RESOURCE + " is missing from the kit's classpath");
			return Json.MAPPER.readValue(in, ModelCatalog.class);
		} catch (IOException e) {
			throw new UncheckedIOException("cannot read " + RESOURCE, e);
		}
	}
}
