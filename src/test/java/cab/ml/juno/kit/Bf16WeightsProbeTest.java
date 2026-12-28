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

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.node.GgufReader;

class Bf16WeightsProbeTest {

	private static QualityProbe.Score score(double nll, int... argmax) {
		return new QualityProbe.Score(nll, argmax, 1, "k", "kv", null);
	}

	@Test
	void theCopyHoldsEachF16WeightRoundedToBf16AndEverythingElseUnchanged(@TempDir Path dir) throws Exception {
		Path f16 = SyntheticGguf.writeF16(dir);
		Path bf16 = dir.resolve("copy.gguf");
		assertThat(Bf16Copy.write(f16, bf16)).isEqualTo(2 + 7 * SyntheticGguf.LAYERS);
		assertThat(Files.size(bf16)).isEqualTo(Files.size(f16));
		try (GgufReader a = GgufReader.open(f16); GgufReader b = GgufReader.open(bf16)) {
			for (String name : new String[] { "token_embd.weight", "output.weight", "blk.2.ffn_down.weight" }) {
				float[] want = a.tensor(name);
				float[] got = b.tensor(name);
				assertThat(got).hasSameSizeAs(want).isNotEqualTo(want);
				for (int i = 0; i < want.length; i++)
					assertThat(Math.abs(got[i] - want[i])).isLessThanOrEqualTo(Math.abs(want[i]) / 256);
			}
			assertThat(b.tensor("blk.0.attn_norm.weight")).containsExactly(a.tensor("blk.0.attn_norm.weight"));
		}
	}

	@Test
	void roundingIsToTheNearestAndTiesGoToEven() {
		assertThat(Bf16Copy.fromFloat(Float.intBitsToFloat(0x3F80_8000))).isEqualTo((short) 0x3F80);
		assertThat(Bf16Copy.fromFloat(Float.intBitsToFloat(0x3F81_8000))).isEqualTo((short) 0x3F82);
		assertThat(Bf16Copy.fromFloat(Float.intBitsToFloat(0x3F80_8001))).isEqualTo((short) 0x3F81);
		assertThat(Bf16Copy.fromFloat(Float.intBitsToFloat(0xBF80_7FFF))).isEqualTo((short) 0xBF80);
	}

	@Test
	void theProbeScoresBothFilesOnTheCpuAndLeavesNoCopyBehind(@TempDir Path dir) throws Exception {
		Path model = SyntheticGguf.writeF16(dir);
		ProbeReport r = new Bf16WeightsProbe().run("bf16-weights.synthetic",
				Map.of("model", model.toString(), "tokens", "64", "childHeap", "1g"));
		assertThat(r.passed()).as(r.checks().toString()).isTrue();
		assertThat(r.checks()).hasSize(2);
		assertThat(r.readings()).extracting(ProbeReport.Reading::name).containsExactly("mean NLL, F16",
				"mean NLL, BF16", "argmax agreement, first 64 positions");
		assertThat(dir).isDirectoryContaining(p -> p.equals(model));
	}

	@Test
	void anNllOverTheBarOrACopyWithoutBf16TensorsFails() {
		assertThat(Bf16WeightsProbe.report("p", 2, 5, score(2.0, 1, 2), score(2.01, 1, 3)).passed()).isTrue();
		assertThat(Bf16WeightsProbe.report("p", 2, 5, score(2.0, 1, 2), score(2.03, 1, 2)).passed()).isFalse();
		assertThat(Bf16WeightsProbe.report("p", 2, 0, score(2.0, 1, 2), score(2.0, 1, 2)).passed()).isFalse();
	}
}
