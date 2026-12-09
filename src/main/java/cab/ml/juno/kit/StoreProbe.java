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

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;

import cab.ml.juno.player.models.ModelCatalog;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.ModelStoreRoutes;
import io.javalin.Javalin;

/**
 * Juno's model store over REST on this machine: the store routes over Juno's own list, in the directory of the
 * default model the kit verified, list both models, show the default model there and refuse an id outside the
 * list. It proves the kit and Juno share the directory and its {@code verified.json}. Nothing is downloaded.
 */
final class StoreProbe implements KitProbe {

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		Path model = Path.of(args.get("model")).toAbsolutePath().normalize();
		ModelStore store = new ModelStore(model.getParent(), ModelCatalog.bundled(),
				ModelStore.hubFetchers(model.getParent()));
		Javalin app = Javalin.create();
		new ModelStoreRoutes(store).register(app);
		app.start("127.0.0.1", 0);
		List<ProbeReport.Check> checks = new ArrayList<>();
		try {
			String base = "http://127.0.0.1:" + app.port() + "/v1/store/models";
			HttpClient http = HttpClient.newHttpClient();

			HttpResponse<String> list = get(http, base);
			JsonNode data = Json.MAPPER.readTree(list.body()).path("data");
			checks.add(new ProbeReport.Check("list", list.statusCode() == 200 && data.size() == ModelCatalog.bundled().models().size()
					&& ModelCatalog.bundled().defaultModel().equals(Json.MAPPER.readTree(list.body()).path("default_model").asText()),
					"HTTP " + list.statusCode() + ", " + data.size() + " models"));

			HttpResponse<String> one = get(http, base + "/" + ModelCatalog.bundled().defaultModel());
			JsonNode m = Json.MAPPER.readTree(one.body());
			String state = m.path("state").asText();
			boolean seen = (state.equals("verified") || state.equals("present")) && model.toString().equals(m.path("path").asText());
			checks.add(new ProbeReport.Check("default model in the shared directory", one.statusCode() == 200 && seen,
					"state " + state + " at " + m.path("path").asText()));

			HttpResponse<String> unknown = get(http, base + "/no-such-model");
			checks.add(new ProbeReport.Check("unknown id refused", unknown.statusCode() == 404,
					"HTTP " + unknown.statusCode()));
		} finally {
			app.stop();
		}
		boolean passed = checks.stream().allMatch(ProbeReport.Check::passed);
		return new ProbeReport(id, ProbeKind.CHECK, passed, checks, List.of(), Map.of("dir", model.getParent().toString()));
	}

	private static HttpResponse<String> get(HttpClient http, String url) throws Exception {
		return http.send(HttpRequest.newBuilder(URI.create(url)).GET().build(), HttpResponse.BodyHandlers.ofString());
	}
}
