import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Scores the single-thread iteration runs: lines "<side> <round> | <shape> | <batch> | <variant> | <median ms> | ...";
 * per shape, batch and variant, A's median ms, each other side's median over A's, and every side's spread. Prints a
 * Markdown table. {@code java Score2.java out2/results.txt}
 */
public class Score2 {

	public static void main(String[] argv) throws Exception {
		Map<String, List<Double>> d = new TreeMap<>();
		TreeSet<String> sides = new TreeSet<>();
		List<String[]> keys = new ArrayList<>();
		for (String line : Files.readAllLines(Path.of(argv[0]))) {
			if (line.isBlank())
				continue;
			String[] p = line.split("\\|");
			for (int i = 0; i < p.length; i++)
				p[i] = p[i].strip();
			String side = p[0].split("\\s+")[0];
			String[] key = { p[1], Integer.toString(Integer.parseInt(p[2])), p[3] };
			d.computeIfAbsent(String.join("\u0000", key) + "\u0000" + side, k -> new ArrayList<>()).add(Double.parseDouble(p[4]));
			sides.add(side);
			if (keys.stream().noneMatch(k -> java.util.Arrays.equals(k, key)))
				keys.add(key);
		}
		keys.sort((x, y) -> {
			int c = x[0].compareTo(y[0]);
			if (c != 0)
				return c;
			c = Integer.compare(Integer.parseInt(x[1]), Integer.parseInt(y[1]));
			return c != 0 ? c : x[2].compareTo(y[2]);
		});
		List<String> others = new ArrayList<>(sides);
		others.remove("A");
		StringBuilder h = new StringBuilder("| Shape | Batch | Variant | A ms | ");
		h.append(String.join(" | ", others.stream().map(s -> s + "/A").toList())).append(" | spread A / ")
				.append(String.join(" / ", others)).append(" |");
		System.out.println(h);
		System.out.println("|---|---|---|---|" + "---|".repeat(others.size()) + "---|");
		for (String[] k : keys) {
			String base = String.join("\u0000", k) + "\u0000";
			double ma = median(d.get(base + "A"));
			List<String> row = new ArrayList<>(List.of(k[0], k[1], k[2], py("%.3f", ma)));
			for (String s : others)
				row.add(py("%.3f", median(d.get(base + s)) / ma));
			List<String> sp = new ArrayList<>();
			for (String s : sides) {
				List<Double> v = d.get(base + s);
				sp.add(py("%.0f%%", (Collections.max(v) - Collections.min(v)) / median(v) * 100));
			}
			row.add(String.join(" / ", sp));
			System.out.println("| " + String.join(" | ", row) + " |");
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
