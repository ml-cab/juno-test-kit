import java.io.IOException;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Paths, the ids files and the number format the oracle files share. */
final class OracleFiles {

	private OracleFiles() {
	}

	/** The kit's root: this file's folder is {@code scripts/embeddings}. */
	static Path kit() {
		Path here = Path.of(System.getProperty("jdk.launcher.sourcefile", "scripts/embeddings/x.java"))
				.toAbsolutePath().getParent();
		return here.getParent().getParent();
	}

	static Path models() {
		String env = System.getenv("JUNO_MODELS_DIR");
		return env != null && !env.isBlank() ? Path.of(env) : Path.of(System.getProperty("user.home"), ".cache", "juno", "models");
	}

	/** Published original weights, one folder per model id: {@code $JUNO_ORIGINALS_DIR} or {@code ~/.cache/juno/originals}. */
	static Path originals() {
		String d = System.getenv("JUNO_ORIGINALS_DIR");
		return d != null ? Path.of(d) : Path.of(System.getProperty("user.home"), ".cache", "juno", "originals");
	}

	static Path junoRoot() {
		String env = System.getenv("JUNO_ROOT");
		return env != null && !env.isBlank() ? Path.of(env) : kit().getParent().resolve("juno");
	}

	/** {@code id <TAB> comma-separated token ids} lines. */
	static List<String[]> ids(Path file) throws IOException {
		List<String[]> out = new ArrayList<>();
		for (String l : Files.readAllLines(file))
			if (!l.isBlank())
				out.add(l.split("\t", 2));
		return out;
	}

	static int[] parseIds(String csv) {
		String[] p = csv.split(",");
		int[] ids = new int[p.length];
		for (int i = 0; i < p.length; i++)
			ids[i] = Integer.parseInt(p[i].strip());
		return ids;
	}

	/**
	 * The shortest decimal that reads back as {@code d}, written as the earlier Python tools wrote it
	 * ({@code repr}): positional for exponents -4 to 15, else {@code 1.5e-05}; so regenerated files diff cleanly.
	 */
	static String repr(double d) {
		if (d == 0)
			return (1 / d < 0) ? "-0.0" : "0.0";
		BigDecimal b = new BigDecimal(Double.toString(d)).stripTrailingZeros();
		String digits = b.unscaledValue().abs().toString();
		int exp = digits.length() - 1 - b.scale();
		String sign = d < 0 ? "-" : "";
		if (exp >= -4 && exp < 16) {
			String plain = b.abs().toPlainString();
			return sign + (plain.contains(".") ? plain : plain + ".0");
		}
		String mant = digits.length() == 1 ? digits : digits.charAt(0) + "." + digits.substring(1);
		return sign + mant + "e" + (exp < 0 ? "-" : "+") + String.format("%02d", Math.abs(exp));
	}
}
