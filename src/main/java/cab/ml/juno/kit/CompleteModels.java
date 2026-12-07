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
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeMap;

import cab.ml.juno.player.models.SupportedModel;

/**
 * {@code assets/complete-models.json} in the kit checkout: every model a kit run ever passed on, with each host
 * and backend it passed on. A model passes on a backend in a run when at least one probe of that backend used it
 * and every such probe ended PASS or DONE; a probe that was not run counts for nothing. Entries are only added or
 * refreshed, never dropped, so the file lists every model Juno was ever tested on, including models the kit's own
 * list no longer carries. A local run records itself when it finishes; {@code ingest} records the run it drafts.
 *
 * @param models by model id, in id order
 */
record CompleteModels(List<Model> models) {

	static final String FILE = "complete-models.json";
	private static final Set<String> PASSING = Set.of(ProbeOutcome.PASS, ProbeOutcome.DONE);

	/** A tested model: its pinned file, as {@link SupportedModel} gives it, and where it passed. */
	record Model(String id, String title, String repository, String repo, String revision, String file, long bytes,
			String sha256, List<Tested> tested) {
	}

	/**
	 * One host and backend the model passed on, refreshed by the latest passing run there.
	 *
	 * @param host       the hardware label, as perf-compare folders name it
	 * @param backend    {@code cpu} or {@code gpu}
	 * @param junoCommit the Juno commit of the latest passing run
	 * @param run        that run's start, UTC
	 */
	record Tested(String host, String backend, String junoCommit, String run) {
	}

	/** One model that passed on one backend in a run. */
	record Pass(String modelId, String backend) {
	}

	CompleteModels {
		models = List.copyOf(models);
	}

	/** {@code assets/complete-models.json} under the kit checkout {@code kitRoot}. */
	static Path file(Path kitRoot) {
		return kitRoot.resolve("assets").resolve(FILE);
	}

	static CompleteModels read(Path file) throws IOException {
		if (!Files.isRegularFile(file))
			return new CompleteModels(List.of());
		CompleteModels c = Json.read(file, CompleteModels.class);
		return c.models() == null ? new CompleteModels(List.of()) : c;
	}

	/** The models that passed per backend among {@code done}, by the probes of {@code catalog}. */
	static List<Pass> passes(List<Probe> catalog, List<ProbeOutcome> done) {
		Map<String, Probe> byId = new LinkedHashMap<>();
		for (Probe p : catalog)
			byId.put(p.id(), p);
		Map<Pass, Boolean> passed = new LinkedHashMap<>();
		for (ProbeOutcome o : done) {
			Probe p = byId.get(o.id());
			if (p == null)
				continue;
			String backend = gpu(p) ? "gpu" : "cpu";
			for (String model : p.models())
				passed.merge(new Pass(model, backend), PASSING.contains(o.status()), Boolean::logicalAnd);
		}
		return passed.entrySet().stream().filter(Map.Entry::getValue).map(Map.Entry::getKey).toList();
	}

	private static boolean gpu(Probe p) {
		return p.requirements().anyGpu() || p.requirements().cuda() || p.requirements().rocm();
	}

	/**
	 * This record with {@code passes} on {@code host} added: a model new to the file is added with its pinned file
	 * from {@code list}; an existing host and backend entry is refreshed. A passing model {@code list} does not
	 * hold is left out, since its pin is unknown.
	 */
	CompleteModels with(List<Pass> passes, List<SupportedModel> list, String host, String junoCommit, String run) {
		Map<String, Model> byId = new TreeMap<>();
		for (Model m : models)
			byId.put(m.id(), m);
		for (Pass p : passes) {
			SupportedModel s = list.stream().filter(x -> x.id().equals(p.modelId())).findFirst().orElse(null);
			if (s == null)
				continue;
			Model m = byId.get(s.id());
			List<Tested> tested = new ArrayList<>(m == null ? List.of() : m.tested());
			tested.removeIf(t -> t.host().equals(host) && t.backend().equals(p.backend()));
			tested.add(new Tested(host, p.backend(), junoCommit, run));
			tested.sort(Comparator.comparing(Tested::host).thenComparing(Tested::backend));
			byId.put(s.id(), new Model(s.id(), s.title(), s.repository(), s.repo(), s.revision(), s.file(), s.bytes(),
					s.sha256(), tested));
		}
		return new CompleteModels(List.copyOf(byId.values()));
	}

	/**
	 * Records the run in {@code runDir} (its {@code manifest.json} and checkpoint) into {@code file}.
	 *
	 * @return the models recorded, as {@code id (backend)}; empty when nothing passed or the run is not a probe run
	 */
	static List<String> record(Path runDir, Path file) throws IOException {
		Path manifestFile = runDir.resolve(Manifest.FILE);
		if (!Files.isRegularFile(manifestFile) || !Files.isRegularFile(runDir.resolve(Checkpoint.FILE)))
			return List.of();
		Manifest m = Manifest.read(manifestFile);
		if (!"run".equals(m.kind()))
			return List.of();
		List<Pass> passes = passes(ProbeCatalog.all(), Checkpoint.load(runDir).done());
		if (passes.isEmpty())
			return List.of();
		String host = Ingest.hostLabel(m.host() == null ? Map.of() : m.host());
		CompleteModels updated = read(file).with(passes, KitModels.all(), host,
				Objects.requireNonNullElse(m.junoCommit(), "unknown"), m.startedUtc());
		Files.createDirectories(file.getParent());
		Json.write(file, updated);
		return passes.stream().filter(p -> KitModels.CATALOG.contains(p.modelId()))
				.map(p -> p.modelId() + " (" + p.backend() + ")").toList();
	}
}
