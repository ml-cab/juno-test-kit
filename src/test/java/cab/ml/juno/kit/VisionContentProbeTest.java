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

import org.junit.jupiter.api.Test;

class VisionContentProbeTest {

	private static boolean[] verdicts(int status, String caption) {
		var checks = VisionContentProbe.checks("", status, caption, "");
		boolean[] v = new boolean[checks.size()];
		for (int i = 0; i < v.length; i++)
			v[i] = checks.get(i).passed();
		return v;
	}

	/** moondream2's captions of the fixture with whole-prompt patch numbering, at both window sizes. */
	@Test
	void captionsOfTheWholeImagePass() {
		assertThat(verdicts(200, " The image features a group of people, including two women and one child. It appears"
				+ " to be a collage or a series of photographs depicting various moments from their lives. There are"
				+ " also several bananas visible throughout the images.")).containsExactly(true, true, true);
		assertThat(verdicts(200, " A family in a kitchen: two Kids, a baby and a bowl of Grapes."))
				.containsExactly(true, true, true);
	}

	/** The captions the restarted patch numbering produced: the image's top-left corner, shelves and a pegboard. */
	@Test
	void captionsOfTheTopLeftCornerFail() {
		assertThat(verdicts(200, " The image shows a kitchen scene with two people standing in it. It appears to be a"
				+ " photo of the interior of someone's home, possibly taken during a gathering or event."))
				.containsExactly(true, false, false);
		assertThat(verdicts(200, " The image shows a kitchen with wooden floors and walls. It features various elements"
				+ " such as cabinets, shelves, and countertops. A person can be seen standing near the center of the"
				+ " scene, possibly preparing food.")).containsExactly(true, false, false);
		assertThat(verdicts(200, " An orange wall in a kitchen.")).containsExactly(true, false, false);
	}

	@Test
	void wordsInsideOtherWordsDoNotCount() {
		assertThat(verdicts(200, " A childless room with a pineapple-shaped lamp and a grapevine on a boyish poster."))
				.containsExactly(true, false, false);
	}

	@Test
	void noAnswerFailsEveryCheck() {
		assertThat(verdicts(500, "")).containsExactly(false, false, false);
		assertThat(verdicts(200, "  ")).containsExactly(false, false, false);
	}
}
