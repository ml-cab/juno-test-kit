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
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import cab.ml.juno.node.GgufQuantizer;
import cab.ml.juno.node.GgufReader;

/**
 * The packed path on a format that no text model of the kit's list has: an F16 model quantized to {@code type} by
 * Juno's own command, then every check of {@link PackedKquantProbe} on the copy. The copy goes to the temporary
 * directory and is deleted afterwards. Q2_K is the published mix: some matrices in Q2_K, the others in Q3_K and Q4_K.
 */
final class PackedFormatProbe implements KitProbe {

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		String type = args.get("type");
		Path model = Path.of(args.get("model"));
		Path dir = Files.createTempDirectory("juno-kit-packed");
		// The chat template is chosen by the file's name, so the copy keeps the model's.
		Path copy = dir.resolve(model.getFileName().toString().replaceFirst("\\.gguf$", "") + "." + type + ".gguf");
		try {
			QuantizeProbe.Run q = QuantizeProbe.quantize(model.toString(), type, copy, args.getOrDefault("childHeap", "6g"));
			long matrices = q.exit() == 0 ? matrices(copy, type) : 0;
			ProbeReport.Check made = new ProbeReport.Check("a copy of the model is quantized to " + type, matrices > 0,
					q.exit() == 0 ? matrices + " matrices in " + type : "quantize exited " + q.exit() + ": " + q.tail());
			Map<String, Object> facts = new LinkedHashMap<>();
			facts.put("format", type);
			if (!made.passed())
				return new ProbeReport(id, ProbeKind.CHECK, false, List.of(made), List.of(), facts);
			facts.put("copyBytes", Files.size(copy));
			Map<String, String> onCopy = new HashMap<>(args);
			onCopy.put("model", copy.toString());
			ProbeReport packed = new PackedKquantProbe().run(id, onCopy);
			List<ProbeReport.Check> checks = new ArrayList<>(List.of(made));
			checks.addAll(packed.checks());
			facts.putAll(packed.facts());
			return new ProbeReport(id, ProbeKind.CHECK, packed.passed(), checks, packed.readings(), facts);
		} finally {
			Files.deleteIfExists(copy);
			Files.deleteIfExists(dir);
		}
	}

	private static long matrices(Path file, String type) throws IOException {
		try (GgufReader r = GgufReader.open(file)) {
			return r.tensorNames().stream().filter(n -> r.tensorDims(n).length == 2)
					.filter(n -> GgufQuantizer.typeName(r.tensorType(n)).equals(type)).count();
		}
	}
}
