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

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The mapped-load probe: its reading of a run's line, the same-tokens check, the /proc parsing, and one real run of
 * both loads on the kit's synthetic model (no model file, no GPU).
 */
class MappedLoadProbeTest {

	private static MappedLoadProbe.Run run(String mode, boolean mapped, long anon, int... tokens) {
		return new MappedLoadProbe.Run(mode, mapped, 1500, 250, 900_000, anon, 1_000_000, anon, 20_000, tokens);
	}

	@Test
	void theRunsLineIsParsed() throws IOException {
		String out = "loading\n" + MappedLoadRunMain.PREFIX + "{\"mode\":\"on\",\"mapped\":true,\"loadMs\":812.5,"
				+ "\"firstTokenMs\":95.0,\"rssAfterLoadKiB\":300000,\"anonAfterLoadKiB\":200000,"
				+ "\"rssAfterFirstKiB\":950000,\"anonAfterFirstKiB\":210000,\"fileAfterFirstKiB\":740000,"
				+ "\"tokens\":[5,7,9]}\nbye\n";
		MappedLoadProbe.Run r = MappedLoadProbe.parse(out, 0);
		assertThat(r.mapped()).isTrue();
		assertThat(r.loadMs()).isEqualTo(812.5);
		assertThat(r.tokens()).containsExactly(5, 7, 9);
	}

	@Test
	void readingsNameBothModesAndScoreNothing() {
		List<ProbeReport.Reading> r = MappedLoadProbe.readings(run("off", false, 700_000, 1), run("on", true, 100_000, 1));
		assertThat(r).hasSize(8);
		assertThat(r.get(0).name()).isEqualTo("load, weights read into memory");
		assertThat(r.get(5).values()).containsExactly(100_000 / 1024.0);
		assertThat(r).allSatisfy(x -> assertThat(x.scored()).isFalse());
		List<ProbeReport.Reading> noProc = MappedLoadProbe.readings(run("off", false, -1, 1), run("on", true, -1, 1));
		assertThat(noProc).hasSize(4);
	}

	@Test
	void differentTokensOrAModeThatDidNotArriveFail() {
		assertThatCode(() -> MappedLoadProbe.requireSameTokens(run("off", false, 1, 3, 4), run("on", true, 1, 3, 4)))
				.doesNotThrowAnyException();
		assertThatThrownBy(() -> MappedLoadProbe.requireSameTokens(run("off", false, 1, 3, 4), run("on", true, 1, 3, 5)))
				.hasMessageContaining("mapped weights decoded");
		assertThatThrownBy(() -> MappedLoadProbe.requireSameTokens(run("off", false, 1, 3), run("auto", false, 1, 3)))
				.hasMessageContaining("did not reach the run");
	}

	@Test
	void procStatusLinesAreRead() {
		long[] m = { -1, -1, -1 };
		MappedLoadRunMain.parseStatusLine("VmRSS:\t  123456 kB", m);
		MappedLoadRunMain.parseStatusLine("RssAnon:\t   2000 kB", m);
		MappedLoadRunMain.parseStatusLine("RssFile:\t 121456 kB", m);
		MappedLoadRunMain.parseStatusLine("Threads:\t 12", m);
		assertThat(m).containsExactly(123456, 2000, 121456);
	}

	/** One real run of both loads on the synthetic model: same tokens, and the mapped load really mapped. */
	@Test
	void theSyntheticModelDecodesTheSameTokensMappedAndRead(@TempDir Path dir) throws Exception {
		Path model = SyntheticGguf.write(dir);
		ProbeReport r = new MappedLoadProbe().run("cpu.mapped-load.synthetic",
				Map.of("model", model.toString(), "tokens", "16", "generated", "4", "childHeap", "1g"));
		assertThat(r.kind()).isEqualTo(ProbeKind.READING);
		assertThat(r.readings().get(1).values()).singleElement().satisfies(v -> assertThat(v).isPositive());
	}
}
