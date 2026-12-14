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
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * How {@code --mmap-weights} changes a load, as a reading: the model loaded twice on the CPU backend, each in a JVM of
 * its own ({@link MappedLoadRunMain}), first with the weights read into memory ({@code off}) and then mapped from the
 * file ({@code on}), the page cache warm for both (the first load reads the file). Readings per mode: handler load
 * time, first-token time for a short prompt, and the process's private (anonymous) and resident memory after the
 * first token (Linux; elsewhere no memory reading).
 *
 * <p>A reading, not a check, except for one thing: the two loads must decode the same greedy tokens, since the
 * kernels read the same bytes either way. Different tokens fail the probe.
 */
final class MappedLoadProbe implements KitProbe {

	/** One {@link MappedLoadRunMain} line. */
	record Run(String mode, boolean mapped, double loadMs, double firstTokenMs, long rssAfterLoadKiB,
			long anonAfterLoadKiB, long rssAfterFirstKiB, long anonAfterFirstKiB, long fileAfterFirstKiB, int[] tokens) {
	}

	@Override
	public ProbeReport run(String id, Map<String, String> args) throws Exception {
		String model = args.get("model");
		int tokens = KitProbe.intArg(args, "tokens", 32);
		int generated = KitProbe.intArg(args, "generated", 8);
		String heap = args.getOrDefault("childHeap", "8g");
		Run copied = launch(model, tokens, generated, heap, "off");
		Run mapped = launch(model, tokens, generated, heap, "on");
		requireSameTokens(copied, mapped);
		Map<String, Object> facts = new LinkedHashMap<>();
		facts.put("tokens", tokens);
		facts.put("generated", generated);
		facts.put("backend", "cpu");
		facts.put("memoryReading", copied.rssAfterFirstKiB() >= 0);
		return new ProbeReport(id, ProbeKind.READING, null, List.of(), readings(copied, mapped), facts);
	}

	/** Fails unless both loads decoded the same greedy tokens and the mapped one really mapped. */
	static void requireSameTokens(Run copied, Run mapped) {
		if (!mapped.mapped() || copied.mapped())
			throw new IllegalStateException("the loads ran as " + copied.mode() + " and " + mapped.mode()
					+ ": --mmap-weights did not reach the run");
		if (!Arrays.equals(copied.tokens(), mapped.tokens()))
			throw new IllegalStateException("mapped weights decoded " + Arrays.toString(mapped.tokens())
					+ ", weights read into memory " + Arrays.toString(copied.tokens()));
	}

	static List<ProbeReport.Reading> readings(Run copied, Run mapped) {
		List<ProbeReport.Reading> r = new java.util.ArrayList<>(List.of(
				new ProbeReport.Reading("load, weights read into memory", "s", List.of(copied.loadMs() / 1000), false,
						false),
				new ProbeReport.Reading("load, weights mapped", "s", List.of(mapped.loadMs() / 1000), false, false),
				new ProbeReport.Reading("first token, weights read into memory", "s",
						List.of(copied.firstTokenMs() / 1000), false, false),
				new ProbeReport.Reading("first token, weights mapped", "s", List.of(mapped.firstTokenMs() / 1000),
						false, false)));
		if (copied.anonAfterFirstKiB() >= 0 && mapped.anonAfterFirstKiB() >= 0) {
			double mib = 1024;
			r.add(new ProbeReport.Reading("private memory after the first token, weights read into memory", "MiB",
					List.of(copied.anonAfterFirstKiB() / mib), false, false));
			r.add(new ProbeReport.Reading("private memory after the first token, weights mapped", "MiB",
					List.of(mapped.anonAfterFirstKiB() / mib), false, false));
			r.add(new ProbeReport.Reading("resident memory after the first token, weights read into memory", "MiB",
					List.of(copied.rssAfterFirstKiB() / mib), false, false));
			r.add(new ProbeReport.Reading("resident memory after the first token, weights mapped", "MiB",
					List.of(mapped.rssAfterFirstKiB() / mib), false, false));
		}
		return r;
	}

	private static Run launch(String model, int tokens, int generated, String heap, String mode)
			throws IOException, InterruptedException {
		List<String> cmd = JvmLauncher.command(heap, false, List.of("-Djuno.mmapWeights=" + mode),
				MappedLoadRunMain.class.getName(), List.of(model, String.valueOf(tokens), String.valueOf(generated)));
		Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
		p.getOutputStream().close();
		String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
		if (!p.waitFor(1, TimeUnit.HOURS)) {
			p.destroyForcibly();
			throw new IOException("the " + mode + " load timed out");
		}
		System.out.println("== --mmap-weights " + mode + " (exit " + p.exitValue() + ")\n" + out);
		return parse(out, p.exitValue());
	}

	/** The run's result line among its output, or an error naming the exit code. */
	static Run parse(String output, int exit) throws IOException {
		for (String line : output.split("\n"))
			if (line.startsWith(MappedLoadRunMain.PREFIX))
				return Json.MAPPER.readValue(line.substring(MappedLoadRunMain.PREFIX.length()), Run.class);
		throw new IOException("the load printed no result (exit " + exit + ")");
	}
}
