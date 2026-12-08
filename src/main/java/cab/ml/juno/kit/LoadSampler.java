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


import java.lang.management.ManagementFactory;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.Set;

/**
 * Samples, once a second while a probe runs, how much of the machine's CPU other processes use: system CPU
 * time minus the probe's process tree and the kit's own, each process's CPU time read at both ends of the
 * second. A second in which one of those processes exited is left out: the CPU it used after its last sample
 * is in the system's load and in no sample of it, so it would count as another program's. A probe that starts
 * many short child JVMs (the kernel width probe starts 24 per attempt) read several points high before this.
 * Every other second it also samples the RAM other programs hold where {@link HostMemory} reads it, and where
 * {@code nvidia-smi} runs, the device memory the probe's processes hold, the device memory others hold, the GPU's
 * utilization while the probe holds none, and whether other compute processes are on the device. It keeps amounts
 * only, never which programs used them.
 */
final class LoadSampler implements AutoCloseable {

	private final com.sun.management.OperatingSystemMXBean os = (com.sun.management.OperatingSystemMXBean) ManagementFactory
			.getOperatingSystemMXBean();
	private final int cpus = Runtime.getRuntime().availableProcessors();
	private final ProcessHandle probe;
	private final Thread thread;
	private final boolean gpu;
	private final boolean ram = HostMemory.readable();
	private volatile boolean stop;
	private double otherCpuSeconds;
	private double wallSeconds;
	private long ownGpuPeakMiB;
	private boolean otherComputeProcess;
	private final List<Integer> gpuPercentOffProbe = new ArrayList<>();
	private final List<Long> otherGpuMiB = new ArrayList<>();
	private final List<Long> otherRamMiB = new ArrayList<>();

	/**
	 * @param gpuPercentBefore the GPU's utilization sampled just before the probe started, when none of its
	 *                         processes was on the device yet; -1 entries are no reading
	 */
	LoadSampler(ProcessHandle probe, boolean gpu, List<Integer> gpuPercentBefore) {
		this.probe = probe;
		this.gpu = gpu;
		for (int p : gpuPercentBefore)
			if (p >= 0)
				gpuPercentOffProbe.add(p);
		this.thread = Thread.ofPlatform().daemon().name("juno-kit-load").start(this::loop);
	}

	private void loop() {
		os.getCpuLoad();
		Map<Long, Double> ownBefore = ownCpu();
		long t0 = System.nanoTime();
		int tick = 0;
		while (!stop) {
			try {
				Thread.sleep(1000);
			} catch (InterruptedException e) {
				return;
			}
			double load = os.getCpuLoad();
			Map<Long, Double> ownNow = ownCpu();
			long t1 = System.nanoTime();
			double dt = (t1 - t0) / 1e9;
			if (load >= 0)
				otherCpuSeconds(load, cpus, dt, ownBefore, ownNow).ifPresent(other -> add(other, dt));
			ownBefore = ownNow;
			t0 = t1;
			if (tick++ % 2 == 0) {
				if (gpu)
					sampleGpu();
				if (ram)
					sampleRam();
			}
		}
	}

	/**
	 * The device first, then the processes, so memory the probe takes between the two calls is not counted as
	 * others'; memory it frees between them (at exit) reads high once, which the median leaves out.
	 */
	private void sampleGpu() {
		GpuLoad.Device d = GpuLoad.device(GpuLoad.query(GpuLoad.DEVICE));
		GpuLoad.Sample s = GpuLoad.computeApps(GpuLoad.query(GpuLoad.COMPUTE_APPS), ownPids());
		synchronized (this) {
			ownGpuPeakMiB = Math.max(ownGpuPeakMiB, s.ownMiB());
			otherComputeProcess |= s.otherProcesses() > 0;
			if (!s.ownKnown())
				return;
			if (d.usedMiB() >= 0)
				otherGpuMiB.add(Math.max(0, d.usedMiB() - s.ownMiB()));
			if (s.ownMiB() == 0 && d.utilizationPercent() >= 0)
				gpuPercentOffProbe.add(d.utilizationPercent());
		}
	}

	private void sampleRam() {
		long bytes = HostMemory.otherBytes(ownPids());
		if (bytes >= 0)
			synchronized (this) {
				otherRamMiB.add(bytes >> 20);
			}
	}

	/** This JVM, the probe and the probe's live descendants. */
	private Set<Long> ownPids() {
		Set<Long> pids = new HashSet<>();
		pids.add(ProcessHandle.current().pid());
		pids.add(probe.pid());
		probe.descendants().forEach(h -> pids.add(h.pid()));
		return pids;
	}

	synchronized long ownGpuPeakMiB() {
		return ownGpuPeakMiB;
	}

	/** Whether another compute process was on the GPU in any sample while the probe ran. */
	synchronized boolean sawOtherComputeProcess() {
		return otherComputeProcess;
	}

	/** What other programs used of the GPU and of memory over the probe so far. */
	synchronized OtherLoad otherLoad() {
		return new OtherLoad(gpuPercentOffProbe.isEmpty() ? -1
				: (int) Math.round(gpuPercentOffProbe.stream().mapToInt(Integer::intValue).average().orElse(0)),
				median(otherGpuMiB), median(otherRamMiB));
	}

	/** The middle sample (the upper one of an even count), or -1 without samples. */
	static long median(List<Long> samples) {
		if (samples.isEmpty())
			return -1;
		List<Long> s = new ArrayList<>(samples);
		Collections.sort(s);
		return s.get(s.size() / 2);
	}

	private synchronized void add(double other, double dt) {
		otherCpuSeconds += other;
		wallSeconds += dt;
	}

	/**
	 * Other programs' CPU seconds in one interval, from the CPU seconds so far of the probe's live processes at its
	 * start ({@code before}) and end ({@code now}), by PID. Empty when a process in {@code before} is gone from
	 * {@code now}: it exited during the interval, and its CPU after the first sample was never read. A process new
	 * in {@code now} started during the interval and counts from zero.
	 */
	static OptionalDouble otherCpuSeconds(double systemLoad, int cpus, double intervalSeconds, Map<Long, Double> before,
			Map<Long, Double> now) {
		if (!now.keySet().containsAll(before.keySet()))
			return OptionalDouble.empty();
		double own = 0;
		for (Map.Entry<Long, Double> e : now.entrySet())
			own += e.getValue() - before.getOrDefault(e.getKey(), 0.0);
		return OptionalDouble.of(otherShareSeconds(systemLoad, cpus, intervalSeconds, own));
	}

	/** CPU seconds others used in an interval: system load times capacity, minus our own, never negative. */
	static double otherShareSeconds(double systemLoad, int cpus, double intervalSeconds, double ownCpuSeconds) {
		return Math.max(0, systemLoad * cpus * intervalSeconds - Math.max(0, ownCpuSeconds));
	}

	/** CPU seconds so far of this JVM, the probe and the probe's live descendants, by PID. */
	private Map<Long, Double> ownCpu() {
		Map<Long, Double> cpu = new HashMap<>();
		record(cpu, ProcessHandle.current());
		record(cpu, probe);
		probe.descendants().forEach(h -> record(cpu, h));
		return cpu;
	}

	private static void record(Map<Long, Double> cpu, ProcessHandle h) {
		h.info().totalCpuDuration().map(Duration::toNanos).ifPresent(ns -> cpu.put(h.pid(), ns / 1e9));
	}

	/** Others' share of the machine's CPU over the probe so far, 0 to 1. */
	synchronized double otherCpuShare() {
		return wallSeconds == 0 ? 0 : otherCpuSeconds / (wallSeconds * cpus);
	}

	@Override
	public void close() {
		stop = true;
		thread.interrupt();
	}
}
