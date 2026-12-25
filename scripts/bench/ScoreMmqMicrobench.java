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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Scores mmq-microbench.sh's results.jsonl: the packed-weight MMQ kernels against the Q4_K kernel.
 *
 * <p>Each line is one PackedMmqMicrobench reading: shape, mode, type, rep (the process), ms (median of the rounds in
 * that process) and device_bytes. Within each rep, a type's speed relative to Q4_K is Q4_K's ms over its own ms, so the
 * ratio is taken between kernels timed side by side in one process. Per shape, mode and type the score is the median of
 * those ratios over the reps, with their min and max: PASS at median >= THRESHOLD (0.85: within 15% of the Q4_K
 * kernel's speed), MISS below it, NOISY when the reps' ratios spread more than 15% of their median (re-run, not
 * scored). For the GEMV modes (gemv, rows8), which read each weight byte once, the effective weight bandwidth (GB/s)
 * and its ratio to Q4_K's are printed beside: reported, not scored.
 *
 * <pre>
 * java ScoreMmqMicrobench.java RESULTS.jsonl [--threshold 0.85]   prints Markdown; exit 0 all PASS, 1 otherwise
 * java ScoreMmqMicrobench.java --selftest
 * </pre>
 */
public class ScoreMmqMicrobench {

	static final String REFERENCE = "Q4_K";
	static final List<String> MODES = List.of("gemv", "rows8", "gemm64", "gemm512");
	static final List<String> GEMV_MODES = List.of("gemv", "rows8");
	static final double DISPERSION = 0.15;

	record Row(String shape, String mode, String type, int reps, double ms, double refMs, double ratio, double min,
			double max, double spread, String verdict, Double gbps, Double gbpsRatio) {
	}

	record Result(List<Row> rows, Map<String, String> verdicts) {
	}

	static Result score(List<Map<String, Object>> lines, double threshold) {
		Map<List<String>, Map<String, Double>> ms = new LinkedHashMap<>();
		Map<List<String>, Double> nbytes = new LinkedHashMap<>();
		for (Map<String, Object> r : lines) {
			ms.computeIfAbsent(List.of(s(r, "shape"), s(r, "mode"), s(r, "type")), k -> new LinkedHashMap<>())
					.put(s(r, "rep"), d(r, "ms"));
			nbytes.put(List.of(s(r, "shape"), s(r, "type")), d(r, "device_bytes"));
		}
		LinkedHashSet<String> shapes = new LinkedHashSet<>(), types = new LinkedHashSet<>();
		for (List<String> k : ms.keySet()) {
			shapes.add(k.get(0));
			if (!k.get(2).equals(REFERENCE))
				types.add(k.get(2));
		}
		List<Row> rows = new ArrayList<>();
		Map<String, String> verdicts = new LinkedHashMap<>();
		for (String t : types)
			verdicts.put(t, "PASS");
		for (String shape : shapes)
			for (String mode : MODES) {
				Map<String, Double> ref = ms.get(List.of(shape, mode, REFERENCE));
				if (ref == null || ref.isEmpty())
					continue;
				for (String t : types) {
					Map<String, Double> own = ms.get(List.of(shape, mode, t));
					if (own == null || own.isEmpty())
						continue;
					List<String> reps = new ArrayList<>(ref.keySet());
					reps.retainAll(own.keySet());
					Collections.sort(reps);
					List<Double> ratios = new ArrayList<>(), ownMs = new ArrayList<>(), refMs = new ArrayList<>();
					for (String k : reps) {
						ratios.add(ref.get(k) / own.get(k));
						ownMs.add(own.get(k));
						refMs.add(ref.get(k));
					}
					double med = median(ratios), mn = Collections.min(ratios), mx = Collections.max(ratios);
					double spread = (mx - mn) / med;
					String verdict = spread > DISPERSION ? "NOISY" : med >= threshold ? "PASS" : "MISS";
					if (!verdict.equals("PASS") && !verdicts.get(t).equals("NOISY"))
						verdicts.put(t, verdict);
					double rowMs = median(ownMs), rowRef = median(refMs);
					Double gbps = null, gbpsRatio = null;
					if (GEMV_MODES.contains(mode)) {
						gbps = nbytes.get(List.of(shape, t)) / (rowMs * 1e-3) / 1e9;
						double refGbps = nbytes.get(List.of(shape, REFERENCE)) / (rowRef * 1e-3) / 1e9;
						gbpsRatio = gbps / refGbps;
					}
					rows.add(new Row(shape, mode, t, reps.size(), rowMs, rowRef, med, mn, mx, spread, verdict, gbps,
							gbpsRatio));
				}
			}
		return new Result(rows, verdicts);
	}

	static String markdown(Result r, double threshold) {
		StringBuilder b = new StringBuilder();
		b.append(py("Score: each kernel's speed relative to %s (Q4_K ms / its ms, per process), median of the processes; PASS at >= %.2f; NOISY when the processes spread more than %.0f%% of the median.%n%n",
				REFERENCE, threshold, DISPERSION * 100));
		b.append("| Shape | Mode | Type | ms (median) | Q4_K ms | x Q4_K speed: median | min | max | Spread | Verdict | Weight GB/s (x Q4_K) |\n");
		b.append("|---|---|---|---|---|---|---|---|---|---|---|\n");
		for (Row w : r.rows()) {
			String bw = w.gbps() == null ? "" : py("%.0f (%.2f)", w.gbps(), w.gbpsRatio());
			b.append(py("| %s | %s | %s | %.4f | %.4f | %.3f | %.3f | %.3f | %.1f%% | %s | %s |%n",
					w.shape(), w.mode(), w.type(), w.ms(), w.refMs(), w.ratio(), w.min(), w.max(), w.spread() * 100,
					w.verdict(), bw));
		}
		b.append("\n| Type | Verdict (every row) |\n|---|---|\n");
		r.verdicts().forEach((t, v) -> b.append("| ").append(t).append(" | ").append(v).append(" |\n"));
		return b.toString().stripTrailing();
	}

	static void selftest() {
		List<Map<String, Object>> data = new ArrayList<>();
		double[][] reps = { { 1, 1.0 }, { 2, 1.1 }, { 3, 0.9 } };
		Map<Integer, Double> wobble = Map.of(1, 0.8, 2, 1.0, 3, 0.9);
		for (double[] rp : reps)
			for (String mode : MODES) {
				int rep = (int) rp[0];
				double q4k = rp[1];
				data.add(line(rep, mode, "Q4_K", q4k, 1000));
				data.add(line(rep, mode, "FAST", q4k / 0.95, 1000));
				data.add(line(rep, mode, "SLOW", q4k / 0.80, 2000));
				data.add(line(rep, mode, "WOBBLY", q4k / wobble.get(rep), 1000));
			}
		Result r = score(data, 0.85);
		check(r.verdicts().equals(Map.of("FAST", "PASS", "SLOW", "MISS", "WOBBLY", "NOISY")), r.verdicts());
		Map<String, Row> gemv = new LinkedHashMap<>();
		for (Row w : r.rows())
			if (w.mode().equals("gemv"))
				gemv.put(w.type(), w);
		check(Math.abs(gemv.get("FAST").ratio() - 0.95) < 1e-9 && Math.abs(gemv.get("SLOW").min() - 0.80) < 1e-9, gemv);
		check(Math.abs(gemv.get("SLOW").gbpsRatio() - 1.6) < 1e-9, gemv.get("SLOW"));
		check(r.rows().stream().filter(w -> w.mode().equals("gemm512")).findFirst().orElseThrow().gbps() == null, "gemm512");
		check(r.rows().size() == 3 * MODES.size(), r.rows().size());
		List<Map<String, Object>> fewer = new ArrayList<>();
		for (Map<String, Object> l : data)
			if (!(l.get("type").equals("SLOW") && l.get("mode").equals("gemv")))
				fewer.add(l);
		r = score(fewer, 0.75);
		check(r.verdicts().get("SLOW").equals("PASS")
				&& r.rows().stream().filter(w -> w.type().equals("SLOW")).count() == MODES.size() - 1, r.verdicts());
		check(markdown(r, 0.75).contains("| SLOW | PASS |"), "markdown");
		System.out.println("score-mmq-microbench selftest: ok");
	}

	static Map<String, Object> line(int rep, String mode, String type, double ms, double bytes) {
		Map<String, Object> m = new LinkedHashMap<>();
		m.put("shape", "8x256");
		m.put("mode", mode);
		m.put("type", type);
		m.put("rep", new Num(Integer.toString(rep)));
		m.put("ms", new Num(Double.toString(ms)));
		m.put("device_bytes", new Num(Double.toString(bytes)));
		return m;
	}

	static void check(boolean ok, Object what) {
		if (!ok)
			throw new AssertionError(String.valueOf(what));
	}

	static String s(Map<String, Object> r, String k) {
		return String.valueOf(r.get(k));
	}

	static double d(Map<String, Object> r, String k) {
		return ((Num) r.get(k)).d();
	}

	public static void main(String[] argv) throws Exception {
		if (argv.length == 1 && argv[0].equals("--selftest")) {
			selftest();
			return;
		}
		double threshold = 0.85;
		if (argv.length == 3 && argv[1].equals("--threshold"))
			threshold = Double.parseDouble(argv[2]);
		else if (argv.length != 1) {
			System.err.println("java ScoreMmqMicrobench.java RESULTS.jsonl [--threshold 0.85]");
			System.exit(2);
		}
		List<Map<String, Object>> lines = new ArrayList<>();
		for (String l : Files.readAllLines(Path.of(argv[0])))
			if (!l.isBlank())
				lines.add(json(l));
		Result r = score(lines, threshold);
		if (r.rows().isEmpty()) {
			System.err.println("no rows to score");
			System.exit(2);
		}
		System.out.println(markdown(r, threshold));
		System.exit(r.verdicts().values().stream().allMatch("PASS"::equals) ? 0 : 1);
	}

	/** A flat JSON object per line: strings, numbers (kept as their text), arrays of numbers, true/false/null. */
	static Map<String, Object> json(String s) {
		Map<String, Object> m = new LinkedHashMap<>();
		int[] i = { s.indexOf(0x7b) + 1 };
		while (true) {
			skip(s, i);
			if (s.charAt(i[0]) == 0x7d)
				return m;
			String key = str(s, i);
			skip(s, i);
			i[0]++; // :
			skip(s, i);
			m.put(key, value(s, i));
			skip(s, i);
			if (s.charAt(i[0]) == 0x2c)
				i[0]++;
		}
	}

	static Object value(String s, int[] i) {
		char c = s.charAt(i[0]);
		if (c == 0x22)
			return str(s, i);
		if (c == 0x5b) {
			List<Object> a = new ArrayList<>();
			i[0]++;
			while (true) {
				skip(s, i);
				if (s.charAt(i[0]) == 0x5d) {
					i[0]++;
					return a;
				}
				a.add(value(s, i));
				skip(s, i);
				if (s.charAt(i[0]) == 0x2c)
					i[0]++;
			}
		}
		int start = i[0];
		while (i[0] < s.length() && ",]} \t\r\n".indexOf(s.charAt(i[0])) < 0)
			i[0]++;
		String t = s.substring(start, i[0]);
		return t.equals("null") ? null : t.equals("true") || t.equals("false") ? Boolean.valueOf(t) : new Num(t);
	}

	static String str(String s, int[] i) {
		StringBuilder b = new StringBuilder();
		i[0]++;
		while (s.charAt(i[0]) != 0x22) {
			char c = s.charAt(i[0]++);
			if (c == 0x5c) {
				char e = s.charAt(i[0]++);
				b.append(e == 0x6e ? (char) 10 : e == 0x74 ? (char) 9 : e == 0x75 ? (char) Integer.parseInt(s.substring(i[0], i[0] += 4), 16) : e);
			} else
				b.append(c);
		}
		i[0]++;
		return b.toString();
	}

	static void skip(String s, int[] i) {
		while (i[0] < s.length() && Character.isWhitespace(s.charAt(i[0])))
			i[0]++;
	}

	/** A JSON number as written: its text prints as Python would print the parsed value for ints and plain decimals. */
	record Num(String text) {
		double d() {
			return Double.parseDouble(text);
		}

		@Override
		public String toString() {
			return text;
		}
	}

	static double median(List<Double> v) {
		List<Double> s = new ArrayList<>(v);
		Collections.sort(s);
		int n = s.size();
		return n % 2 == 1 ? s.get(n / 2) : (s.get(n / 2 - 1) + s.get(n / 2)) / 2;
	}

	/**
	 * String.format for %s, %d, %.Nf, %% and %n, with %.Nf rounded as Python rounds: the double's exact binary value,
	 * ties to even. Java's own %.Nf rounds the shortest decimal form half-up, which differs in the last digit.
	 */
	static String py(String fmt, Object... args) {
		StringBuilder b = new StringBuilder();
		int a = 0;
		for (int i = 0; i < fmt.length(); i++) {
			char c = fmt.charAt(i);
			if (c != '%') {
				b.append(c);
				continue;
			}
			char n = fmt.charAt(++i);
			if (n == '%')
				b.append('%');
			else if (n == 'n')
				b.append('\n');
			else if (n == 's' || n == 'd')
				b.append(args[a++]);
			else if (n == '.') {
				int j = i + 1;
				while (Character.isDigit(fmt.charAt(j)))
					j++;
				int places = Integer.parseInt(fmt.substring(i + 1, j));
				double x = ((Number) args[a++]).doubleValue();
				b.append(new java.math.BigDecimal(x).setScale(places, java.math.RoundingMode.HALF_EVEN).toPlainString());
				i = j; // the 'f'
			} else
				throw new IllegalArgumentException("format " + fmt);
		}
		return b.toString();
	}
}
