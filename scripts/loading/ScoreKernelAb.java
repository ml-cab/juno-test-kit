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
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Scores kernel-ab.sh's results.jsonl: per bench, shape or type, batch and variant, the median over rounds of each
 * side's median ms/call, and B/A. Threshold: B/A <= 1.05 for the production variants. A row whose repetitions (all
 * rounds, one side) spread more than 15% of their median is NOISY and not scored. Prints a Markdown table; exit 1 when
 * a scored row fails.
 *
 * <pre>
 * java ScoreKernelAb.java RESULTS.jsonl
 * </pre>
 */
public class ScoreKernelAb {

	static final double THRESHOLD = 1.05;
	static final Set<String> PRODUCTION = Set.of("gemm", "decode-batch", "single-calls", "a-float-ws", "a-float-per-row",
			"d-int-gemm");

	public static void main(String[] argv) throws Exception {
		Map<List<String>, Map<String, List<Double>>> groups = new LinkedHashMap<>();
		for (String l : Files.readAllLines(Path.of(argv[0]))) {
			if (l.isBlank())
				continue;
			Map<String, Object> r = json(l);
			String shape = nonEmpty(r.get("shape")) ? str(r.get("shape")) : nonEmpty(r.get("type")) ? str(r.get("type")) : "";
			String batch = r.containsKey("batch") ? str(r.get("batch")) : "";
			List<String> key = List.of(str(r.get("bench")), shape, batch, str(r.get("variant")));
			Map<String, List<Double>> side = groups.computeIfAbsent(key, k -> {
				Map<String, List<Double>> m = new LinkedHashMap<>();
				for (String n : List.of("A", "B", "Areps", "Breps"))
					m.put(n, new ArrayList<>());
				return m;
			});
			String sd = str(r.get("side"));
			side.get(sd).add(((Num) r.get("median_ms")).d());
			Object reps = nonEmpty(r.get("ms")) ? r.get("ms") : r.get("ms_per_call");
			if (reps instanceof List<?> list)
				for (Object o : list)
					side.get(sd + "reps").add(((Num) o).d());
		}
		System.out.println("| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |");
		System.out.println("|---|---|---|---|---|---|---|---|---|");
		int fails = 0, noisy = 0, scored = 0;
		List<List<String>> keys = new ArrayList<>(groups.keySet());
		keys.sort((x, y) -> {
			for (int i = 0; i < x.size(); i++) {
				int c = x.get(i).compareTo(y.get(i));
				if (c != 0)
					return c;
			}
			return 0;
		});
		for (List<String> key : keys) {
			Map<String, List<Double>> g = groups.get(key);
			if (g.get("A").isEmpty() || g.get("B").isEmpty())
				continue;
			double a = median(g.get("A")), b = median(g.get("B"));
			double sa = spread(g.get("Areps")), sb = spread(g.get("Breps"));
			double ratio = b / a;
			boolean gated = key.get(0).equals("float-path") || PRODUCTION.contains(key.get(3));
			String verdict;
			if (!gated)
				verdict = "reported";
			else if (Math.max(sa, sb) > 0.15) {
				verdict = "NOISY";
				noisy++;
			} else {
				scored++;
				verdict = ratio <= THRESHOLD ? "PASS" : "FAIL";
				if (verdict.equals("FAIL"))
					fails++;
			}
			System.out.println(py("| %s | %s | %s | %s | %.3f | %.3f | %.3f | %.0f%% / %.0f%% | %s |",
					key.get(0), key.get(1), key.get(2), key.get(3), a, b, ratio, sa * 100, sb * 100, verdict));
		}
		System.out.println();
		System.out.println(py("scored %d, failed %d, noisy %d (threshold B/A <= %s; spread > 15%% is NOISY)",
				scored, fails, noisy, THRESHOLD));
		System.exit(fails > 0 ? 1 : 0);
	}

	static boolean nonEmpty(Object o) {
		return o != null && !(o instanceof String s && s.isEmpty()) && !(o instanceof List<?> l && l.isEmpty());
	}

	static String str(Object o) {
		return o == null ? "None" : String.valueOf(o);
	}

	static double spread(List<Double> v) {
		if (v.isEmpty())
			return 0.0;
		double m = median(v);
		return m == 0 ? 0.0 : (Collections.max(v) - Collections.min(v)) / m;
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
