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

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

/** What the console shows of a failed Maven build: the errors worth reading, and why when the cause is known. */
class BuildOutputTest {

	private static final String GEN = "/home/u/juno/api/target/generated-sources/protobuf/java/cab/ml/juno/api/grpc/";

	/**
	 * A failed build of Juno as Maven reports it: every compile error twice (in the compiler's block and again in
	 * the "Failed to execute goal" block), then its help boilerplate. Here an IDE's incremental build had emptied the
	 * generated protobuf folder while the kit's build compiled it.
	 */
	private static List<String> vanishedSourcesFailure() {
		List<String> block = new ArrayList<>();
		for (String f : List.of("ForwardResponseOrBuilder", "InferenceProto", "InferenceRequest",
				"InferenceRequestOrBuilder", "InferenceResponse", "InferenceResponseOrBuilder", "LoadShardRequest",
				"LoadShardRequestOrBuilder", "LoadShardResponse", "LoadShardResponseOrBuilder", "NodeStatusRequest"))
			block.add("[ERROR] " + GEN + f + ".java: error reading " + GEN + f + ".java; " + GEN + f + ".java");
		List<String> lines = new ArrayList<>();
		lines.add("[ERROR] COMPILATION ERROR : ");
		lines.addAll(block);
		lines.add("[ERROR] Failed to execute goal org.apache.maven.plugins:maven-compiler-plugin:3.13.0:compile"
				+ " (default-compile) on project api: Compilation failure: Compilation failure: ");
		lines.addAll(block);
		lines.addAll(List.of("[ERROR] -> [Help 1]", "[ERROR] ",
				"[ERROR] To see the full stack trace of the errors, re-run Maven with the -e switch.",
				"[ERROR] Re-run Maven using the -X switch to enable full debug logging.", "[ERROR] ",
				"[ERROR] For more information about the errors and possible solutions, please read the following articles:",
				"[ERROR] [Help 1] http://cwiki.apache.org/confluence/display/MAVEN/MojoFailureException", "[ERROR] ",
				"[ERROR] After correcting the problems, you can resume the build with the command",
				"[ERROR]   mvn <args> -rf :api"));
		return lines;
	}

	@Test
	void aFailedBuildShowsEachErrorOnceWithoutMavensBoilerplateAndAtMostEightLines() {
		List<String> shown = KitBootstrap.buildErrors(vanishedSourcesFailure(), 8);
		assertThat(shown).hasSize(9).doesNotHaveDuplicates();
		assertThat(shown.get(0)).startsWith(GEN + "ForwardResponseOrBuilder.java: error reading").hasSizeLessThanOrEqualTo(160);
		assertThat(shown.get(8)).isEqualTo("... 4 more in the build log");
		assertThat(String.join("\n", shown)).doesNotContain("[ERROR]", "Help 1", "-rf :api", "COMPILATION ERROR");
	}

	@Test
	void generatedSourcesThatVanishedMidCompileAreExplained() {
		assertThat(KitBootstrap.buildHint(vanishedSourcesFailure())).contains("Another build of Juno")
				.contains("IDE");
		assertThat(KitBootstrap.buildHint(List.of("[ERROR] /home/u/juno/node/src/main/java/A.java:[3,8] cannot find"
				+ " symbol"))).isNull();
	}
}
