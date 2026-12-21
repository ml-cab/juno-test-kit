package cab.ml.juno.kit;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Collectors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The two tokenizer probes without a model file: the comparison on the kit's fixtures, the timing on a synthetic model. */
class TokenizerProbesTest {

	private static final String TINYLLAMA = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf";

	/** An encoder that answers as the fixtures expect, but for the listed divergences, where it answers nothing. */
	private static Function<String, int[]> asExpected(String fileName, Map<String, int[]> instead) throws IOException {
		TokenizerParityProbe.FileEntry file = TokenizerParityProbe.file(fileName);
		Set<String> excused = TokenizerParityProbe.rows("known-divergences.tsv").stream()
				.filter(f -> f[0].equals(file.vocabulary())).flatMap(f -> Arrays.stream(f[2].split(",")))
				.collect(Collectors.toSet());
		Map<String, String> corpus = TokenizerParityProbe.corpus();
		Map<String, int[]> byText = new HashMap<>();
		for (String[] f : TokenizerParityProbe.rows("expected/" + file.vocabulary() + ".ids.tsv")) {
			int[] ids = file.withBos(Arrays.stream(f[1].split(",")).mapToInt(Integer::parseInt).toArray());
			byText.put(corpus.get(f[0]), instead.getOrDefault(f[0], excused.contains(f[0]) ? new int[0] : ids));
		}
		return byText::get;
	}

	@Test
	void parityPassesOnTheExpectedIdsAndNamesTheTextThatDiffers() throws Exception {
		ProbeReport.Check equal = TokenizerParityProbe.compare(TINYLLAMA, asExpected(TINYLLAMA, Map.of()));
		assertThat(equal.passed()).as(equal.detail()).isTrue();
		assertThat(equal.detail()).contains("7 different on purpose");

		ProbeReport.Check wrong = TokenizerParityProbe.compare(TINYLLAMA,
				asExpected(TINYLLAMA, Map.of("quality", new int[] { 1, 2, 3 })));
		assertThat(wrong.passed()).isFalse();
		assertThat(wrong.detail()).contains("1 of 66").contains("quality");
	}

	@Test
	void aListedDivergenceThatIsGoneFailsTheCheck() throws Exception {
		TokenizerParityProbe.FileEntry file = TokenizerParityProbe.file(TINYLLAMA);
		int[] trained = TokenizerParityProbe.rows("expected/" + file.vocabulary() + ".ids.tsv").stream()
				.filter(f -> f[0].equals("boundary-eos")).findFirst()
				.map(f -> file.withBos(Arrays.stream(f[1].split(",")).mapToInt(Integer::parseInt).toArray())).orElseThrow();

		ProbeReport.Check gone = TokenizerParityProbe.compare(TINYLLAMA, asExpected(TINYLLAMA, Map.of("boundary-eos", trained)));
		assertThat(gone.passed()).isFalse();
		assertThat(gone.detail()).contains("boundary-eos (listed as different, but equal)");
	}

	@Test
	void theFixturesHoldEveryModelTheProbeNamesAndEveryText() throws Exception {
		Probe parity = ProbeCatalog.all().stream().filter(p -> p.id().equals("tokenizer.parity")).findFirst().orElseThrow();
		Set<String> texts = TokenizerParityProbe.corpus().keySet();
		for (String model : parity.models()) {
			String vocabulary = TokenizerParityProbe.file(KitModels.byId(model).file()).vocabulary();
			assertThat(TokenizerParityProbe.rows("expected/" + vocabulary + ".ids.tsv")).as(model).extracting(f -> f[0])
					.containsExactlyElementsOf(texts);
		}
		assertThatThrownBy(() -> TokenizerParityProbe.file("unknown.gguf")).hasMessageContaining("unknown.gguf");
	}

	@Test
	void encodeTimeReadsEachLengthAndTheChatFiveTimes(@TempDir Path dir) throws Exception {
		ProbeReport r = new EncodeTimeProbe().run("tokenizer.encode-time",
				Map.of("model.synthetic", SyntheticGguf.write(dir).toString(), "words", "50,150"));

		assertThat(r.readings()).hasSize(3).allSatisfy(x -> {
			assertThat(x.unit()).isEqualTo("ms");
			assertThat(x.values()).hasSize(5).allSatisfy(v -> assertThat(v).isPositive());
		});
		assertThat(r.readings()).extracting(ProbeReport.Reading::name).first().asString().startsWith("encode 50 words, ");
		assertThat(EncodeTimeProbe.words("one two\nthree", 5)).isEqualTo("one two\nthree\none two");
		assertThat(List.of(EncodeTimeProbe.words(QualityProbe.text(), 2048).split("\\s+"))).hasSize(2048);
	}
}
