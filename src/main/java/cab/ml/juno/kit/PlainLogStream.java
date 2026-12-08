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

import java.io.IOException;
import java.io.OutputStream;

/**
 * The console's text as a log file keeps it: ANSI escape sequences (colors, cursor moves, erases) and carriage
 * returns are dropped, so {@code kit.log} reads as plain lines whatever the console showed.
 */
final class PlainLogStream extends OutputStream {

	private static final int ESC = 0x1b;

	private final OutputStream file;
	/** 0: text; 1: after ESC; 2: inside a control sequence ({@code ESC [ ... final byte}). */
	private int state;

	PlainLogStream(OutputStream file) {
		this.file = file;
	}

	@Override
	public void write(int b) throws IOException {
		b &= 0xff;
		switch (state) {
		case 0 -> {
			if (b == ESC)
				state = 1;
			else if (b != '\r')
				file.write(b);
		}
		case 1 -> state = b == '[' ? 2 : 0;
		default -> {
			if (b >= 0x40 && b <= 0x7e)
				state = 0;
		}
		}
	}

	@Override
	public void flush() throws IOException {
		file.flush();
	}

	@Override
	public void close() throws IOException {
		file.close();
	}
}
