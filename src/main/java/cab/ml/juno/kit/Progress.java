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
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * What the tester sees while probes run. On a live terminal ({@link ConsoleStyle#live()}) a two-line block at the
 * bottom redraws every second: the probe running with its time and whether to leave the machine idle, then the whole
 * run's bar, position, elapsed time and time left. A finished probe replaces the block with one line ({@link
 * ProgressLines#finished}). Elsewhere each probe prints a line as it starts and one as it ends.
 *
 * <p>
 * Finished lines go to {@code out}, which also writes {@code kit.log}; the redraws go to {@code console} only, so the
 * log holds one line per probe.
 */
final class Progress implements RunSession.Listener {

	/** Move to the start of the live block's first line. */
	private static final String UP = "\r\033[1A";
	/** Erase from the cursor to the end of the line. */
	private static final String ERASE = "\033[K";

	private final PrintStream out;
	private final PrintStream console;
	private final ConsoleStyle style;
	private final List<Probe> all;
	private final double scale;
	private final Path probesDir;
	private final long start = System.nanoTime();
	private final List<Estimator.Finished> finished = new ArrayList<>();
	private final Object lock = new Object();
	private Thread ticker;
	private Probe current;
	private long probeStart;
	private int index;
	private int total;
	private boolean blockShown;

	/**
	 * @param all       the probes this session runs, in order
	 * @param probesDir where the probes' reports are, for the check counts of finished lines
	 */
	Progress(PrintStream out, PrintStream console, ConsoleStyle style, List<Probe> all, double scale, Path probesDir) {
		this.out = out;
		this.console = console;
		this.style = style;
		this.all = List.copyOf(all);
		this.scale = scale;
		this.probesDir = probesDir;
	}

	@Override
	public void started(Probe probe, int index, int total) {
		synchronized (lock) {
			this.current = probe;
			this.probeStart = System.nanoTime();
			this.index = index;
			this.total = total;
			if (!style.live()) {
				out.println(ProgressLines.startedPlain(probe, index, total,
						Estimator.expected(probe, finished, scale).toSeconds()));
				return;
			}
			console.print(block() + ERASE);
			console.flush();
			blockShown = true;
		}
		ticker = Thread.ofPlatform().daemon().name("kit-progress").start(() -> {
			try {
				while (true) {
					Thread.sleep(1000);
					synchronized (lock) {
						if (!blockShown)
							return;
						console.print(UP + block() + ERASE);
						console.flush();
					}
				}
			} catch (InterruptedException ignored) {
			}
		});
	}

	@Override
	public void finished(Probe probe, ProbeOutcome outcome, int index, int total) {
		Thread t = ticker;
		if (t != null) {
			t.interrupt();
			try {
				t.join(2000);
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
			}
		}
		synchronized (lock) {
			finished.add(new Estimator.Finished(probe, Duration.ofMillis(outcome.wallMillis()), outcome.attempts()));
			String line = ProgressLines.finished(probe.title(), outcome.status(), outcome.wallMillis(),
					ProgressLines.detail(outcome, report(probe), style), style);
			if (blockShown) {
				console.print("\r" + ERASE + "\033[1A\r" + ERASE);
				console.flush();
				blockShown = false;
				out.println(line);
			} else {
				List<Probe> left = left();
				out.println(line + (left.isEmpty() ? ""
						: style.dim("  (" + clock(elapsed()) + " elapsed, "
								+ ProgressLines.left(Estimator.remaining(finished, left, scale).point().toSeconds())
								+ ")")));
			}
			current = null;
		}
	}

	/** The live block: the running line, a line break, the status line. Caller holds {@link #lock}. */
	private String block() {
		double probeSeconds = (System.nanoTime() - probeStart) / 1e9;
		double expected = Estimator.expected(current, finished, scale).toSeconds();
		List<Probe> after = left();
		after.remove(current);
		double left = Estimator.remaining(finished, after, scale).point().toSeconds()
				+ Math.max(expected - probeSeconds, 5);
		double elapsed = elapsed();
		double fraction = Math.min(0.99, elapsed / Math.max(1, elapsed + left));
		return ProgressLines.running(current, probeSeconds, style) + ERASE + "\n"
				+ ProgressLines.status(fraction, index, total, elapsed, left, style);
	}

	private List<Probe> left() {
		List<Probe> left = new ArrayList<>(all);
		left.removeIf(p -> finished.stream().anyMatch(f -> f.probe().id().equals(p.id())));
		return left;
	}

	private double elapsed() {
		return (System.nanoTime() - start) / 1e9;
	}

	private ProbeReport report(Probe probe) {
		Path f = probesDir.resolve(probe.id() + ".json");
		try {
			return Files.isRegularFile(f) ? Json.read(f, ProbeReport.class) : null;
		} catch (IOException e) {
			return null;
		}
	}

	static String minutes(double seconds) {
		return seconds < 90 ? Math.round(seconds) + " s" : Math.round(seconds / 60) + " min";
	}

	static String clock(double seconds) {
		long s = Math.round(seconds);
		return s >= 3600 ? String.format(Locale.ROOT, "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60)
				: String.format(Locale.ROOT, "%d:%02d", s / 60, s % 60);
	}
}
