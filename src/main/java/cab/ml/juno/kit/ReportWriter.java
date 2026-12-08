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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * Writes {@code SUMMARY.txt} ({@link SummaryText}) and {@code report.html} ({@link HtmlReport}) for a run directory,
 * both from one {@link RunSummary} of its probe reports.
 */
final class ReportWriter {

	static final String SUMMARY = "SUMMARY.txt";
	static final String REPORT = "report.html";

	private ReportWriter() {
	}

	static RunSummary write(Path runDir, Manifest m, HostInfo host, Checkpoint cp, List<Selection.Skip> skipped)
			throws IOException {
		RunSummary s = RunSummary.of(m, host, cp, skipped, runDir.resolve(RunSession.PROBES_DIR));
		Files.writeString(runDir.resolve(SUMMARY), SummaryText.render(s));
		Files.writeString(runDir.resolve(REPORT), HtmlReport.render(s));
		return s;
	}
}
