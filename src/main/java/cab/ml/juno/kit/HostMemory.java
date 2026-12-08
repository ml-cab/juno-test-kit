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
import java.util.Collection;

/**
 * The RAM other programs hold, read from {@code /proc} on Linux; elsewhere there is no reading. In use is
 * {@code MemTotal - MemAvailable}; a process's own share of it is its anonymous and shared-memory resident pages
 * ({@code RssAnon + RssShmem}). Its file-backed pages, a memory-mapped model among them, are page cache that
 * {@code MemAvailable} already counts as available, so they are in neither figure.
 */
final class HostMemory {

	private static final Path MEMINFO = Path.of("/proc/meminfo");

	private HostMemory() {
	}

	/** Whether this machine gives a reading. */
	static boolean readable() {
		return Files.isReadable(MEMINFO);
	}

	/**
	 * Bytes in use that none of {@code pids} holds, or -1 without a reading: no {@code /proc}, or one of them exited
	 * between listing and reading, so its memory would count as another program's.
	 */
	static long otherBytes(Collection<Long> pids) {
		long own = 0;
		for (long pid : pids) {
			long b = ownBytes(read(Path.of("/proc", Long.toString(pid), "status")));
			if (b < 0)
				return -1;
			own += b;
		}
		long inUse = inUseBytes(read(MEMINFO));
		return inUse < 0 ? -1 : Math.max(0, inUse - own);
	}

	/** {@code MemTotal - MemAvailable} in bytes from {@code /proc/meminfo}, or -1. */
	static long inUseBytes(String meminfo) {
		long total = kib(meminfo, "MemTotal");
		long available = kib(meminfo, "MemAvailable");
		return total < 0 || available < 0 ? -1 : Math.max(0, total - available) * 1024;
	}

	/** {@code RssAnon + RssShmem} in bytes from {@code /proc/<pid>/status}, or -1 (a zombie has neither). */
	static long ownBytes(String status) {
		long anon = kib(status, "RssAnon");
		long shmem = kib(status, "RssShmem");
		return anon < 0 ? -1 : (anon + Math.max(0, shmem)) * 1024;
	}

	/** The value of a {@code Key:   123 kB} line, or -1. */
	private static long kib(String text, String key) {
		for (String line : text.split("\n")) {
			if (!line.startsWith(key + ":"))
				continue;
			String v = line.substring(key.length() + 1).trim();
			int space = v.indexOf(' ');
			try {
				return Long.parseLong(space < 0 ? v : v.substring(0, space));
			} catch (NumberFormatException e) {
				return -1;
			}
		}
		return -1;
	}

	private static String read(Path p) {
		try {
			return Files.readString(p);
		} catch (IOException | RuntimeException e) {
			return "";
		}
	}
}
