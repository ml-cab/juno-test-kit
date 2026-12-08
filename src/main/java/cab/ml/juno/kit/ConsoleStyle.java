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

import java.io.Console;
import java.util.Locale;

import cab.ml.juno.player.Color;

/**
 * How the kit writes to the console, decided once at start.
 *
 * @param live    a terminal that understands ANSI cursor movement: the progress block redraws in place; otherwise
 *                each probe prints plain lines (a pipe, a file, a {@code dumb} terminal)
 * @param color   colors on a live terminal, unless {@code NO_COLOR} is set or {@code --no-color} is given
 * @param unicode the console encoding is UTF-8, so the progress bar may use block characters; ASCII otherwise
 */
record ConsoleStyle(boolean live, boolean color, boolean unicode) {

	static final ConsoleStyle PLAIN = new ConsoleStyle(false, false, false);

	/** {@code stdoutEncoding} as the JVM saw the console before any stream was rewired. */
	static ConsoleStyle detect(boolean noColor, String stdoutEncoding) {
		Console c = System.console();
		boolean live = c != null && c.isTerminal() && !"dumb".equals(System.getenv("TERM"));
		String noColorEnv = System.getenv("NO_COLOR");
		boolean color = live && !noColor && (noColorEnv == null || noColorEnv.isEmpty());
		boolean unicode = stdoutEncoding != null && stdoutEncoding.toUpperCase(Locale.ROOT).replace("-", "")
				.equals("UTF8");
		return new ConsoleStyle(live, color, unicode);
	}

	/** A probe status, padded to five columns and colored by what it means. */
	String status(String status) {
		String padded = String.format(Locale.ROOT, "%-5s", status);
		return paint(switch (status) {
		case ProbeOutcome.PASS -> Color.GREEN_BOLD;
		case ProbeOutcome.DONE -> Color.CYAN_BOLD;
		case ProbeOutcome.NOISY, "RUN" -> Color.YELLOW_BOLD;
		case RunSummary.NOT_RUN, "SKIP" -> Color.DIM;
		default -> Color.RED_BOLD;
		}, padded);
	}

	String bold(String s) {
		return paint(Color.WHITE_BOLD, s);
	}

	String dim(String s) {
		return paint(Color.DIM, s);
	}

	String warn(String s) {
		return paint(Color.YELLOW_BOLD, s);
	}

	String good(String s) {
		return paint(Color.GREEN_BOLD, s);
	}

	String bad(String s) {
		return paint(Color.RED_BOLD, s);
	}

	String measured(String s) {
		return paint(Color.CYAN_BOLD, s);
	}

	String filled(String s) {
		return paint(Color.GREEN, s);
	}

	private String paint(String code, String s) {
		return color && !s.isEmpty() ? code + s + Color.RESET : s;
	}
}
