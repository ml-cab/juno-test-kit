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

import java.util.List;

/**
 * {@code report.html}: a {@link RunSummary} as one self-contained page. Inline CSS, no script, nothing loaded from
 * the network, light and dark by the reader's system setting. A failed, crashed or unfinished probe opens its details;
 * passing ones open on a click.
 */
final class HtmlReport {

	private HtmlReport() {
	}

	private static final String CSS = """
			:root{--bg:#f6f7f9;--surface:#fff;--ink:#18202b;--muted:#5b6676;--line:#dde2e9;\
			--pass:#1d7a4a;--pass-bg:#e3f3ea;--fail:#b42318;--fail-bg:#fbe7e5;--done:#0e6f86;--done-bg:#e0f1f5;\
			--warn:#965a06;--warn-bg:#fdf1dc;--skip:#6b7482;--skip-bg:#eceff3;\
			--ui:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;\
			--mono:ui-monospace,"SFMono-Regular","Cascadia Mono",Menlo,Consolas,monospace;color-scheme:light}
			@media (prefers-color-scheme:dark){:root{--bg:#12161c;--surface:#1a2029;--ink:#e5eaf0;--muted:#9aa5b4;\
			--line:#2c3542;--pass:#6fd29c;--pass-bg:#18352a;--fail:#ff8f86;--fail-bg:#3d1f1d;--done:#6cc9dd;\
			--done-bg:#163440;--warn:#f0c26a;--warn-bg:#3a2c12;--skip:#a3acb9;--skip-bg:#262d37;color-scheme:dark}}
			*{box-sizing:border-box}
			body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 var(--ui)}
			main{max-width:1060px;margin:0 auto;padding:28px max(16px,env(safe-area-inset-left)) 56px;display:grid;gap:26px}
			h1,h2,h3{margin:0;line-height:1.25;text-wrap:balance}h1{font-size:1.55rem}h2{font-size:1.15rem}\
			h3{font-size:1rem}
			p{margin:0}.muted{color:var(--muted)}.mono{font-family:var(--mono)}
			.eyebrow{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}
			header{display:grid;gap:6px}
			.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
			.tile{border-radius:8px;padding:12px 14px;display:grid;gap:2px}\
			.tile b{font-size:1.6rem;line-height:1.1;font-variant-numeric:tabular-nums}.tile small{font-size:.82rem}
			.t-pass{background:var(--pass-bg);color:var(--pass)}.t-fail{background:var(--fail-bg);color:var(--fail)}
			.t-done{background:var(--done-bg);color:var(--done)}.t-warn{background:var(--warn-bg);color:var(--warn)}
			.t-skip{background:var(--skip-bg);color:var(--skip)}
			.attention{border:1px solid var(--warn);background:var(--warn-bg);border-radius:8px;padding:12px 16px;\
			display:grid;gap:6px}.attention h2{color:var(--warn);font-size:.95rem}
			.attention ul{margin:0;padding-left:1.1em;display:grid;gap:4px;font-size:.92rem}
			.host{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:6px 28px;margin:0;\
			border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding-block:14px}
			.host div{display:grid;grid-template-columns:86px 1fr;gap:8px;font-size:.9rem;min-width:0}
			.host dt{color:var(--muted);font-size:.76rem;text-transform:uppercase;letter-spacing:.06em;padding-top:2px}
			.host dd{margin:0;min-width:0;overflow-wrap:anywhere}
			section{display:grid;gap:10px}
			.pill{display:inline-block;font:600 .72rem/1 var(--mono);letter-spacing:.04em;padding:5px 8px;\
			border-radius:999px;text-align:center;min-width:62px;white-space:nowrap}
			.p-pass{background:var(--pass-bg);color:var(--pass)}.p-done{background:var(--done-bg);color:var(--done)}
			.p-fail{background:var(--fail-bg);color:var(--fail)}.p-warn{background:var(--warn-bg);color:var(--warn)}
			.p-skip{background:var(--skip-bg);color:var(--skip)}
			.probes{border:1px solid var(--line);border-radius:8px;background:var(--surface)}
			.probes>*+*{border-top:1px solid var(--line)}
			.row{display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:center;padding:10px 14px}
			details>summary{list-style:none;cursor:pointer}details>summary::-webkit-details-marker{display:none}
			details>summary.row{grid-template-columns:auto 1fr auto auto}
			details>summary.row::after{content:"+";color:var(--muted);font-family:var(--mono)}
			details[open]>summary.row::after{content:"\\2212"}
			summary:focus-visible{outline:2px solid var(--done);outline-offset:-2px}
			.row .t{min-width:0;overflow-wrap:anywhere}.row .sub{color:var(--muted);font:.8rem var(--mono);margin-left:6px}
			.row .tm{color:var(--muted);font-size:.85rem;font-variant-numeric:tabular-nums}
			.note{color:var(--muted);font-size:.84rem;padding:0 14px 10px 92px;overflow-wrap:anywhere}
			ol.checks{margin:0;padding:0 14px 12px 92px;list-style:none;display:grid;gap:4px;font-size:.88rem}
			ol.checks li{display:grid;grid-template-columns:3em 1fr;gap:6px;min-width:0}
			.ok{color:var(--pass);font:600 .8rem var(--mono)}.no{color:var(--fail);font:600 .8rem var(--mono)}
			.d{color:var(--muted);font:.8rem var(--mono);overflow-wrap:anywhere}
			.tbl{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
			table{border-collapse:collapse;width:100%;font-size:.88rem}
			th,td{padding:8px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap;\
			font-variant-numeric:tabular-nums}
			th:first-child,td:first-child{text-align:left}tbody tr:last-child td{border-bottom:0}
			th{font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600;\
			background:var(--bg)}
			.foot{color:var(--muted);font-size:.82rem}
			.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{background:var(--skip-bg);color:var(--skip);\
			border-radius:6px;padding:3px 8px;font-size:.82rem}
			@media (max-width:640px){.note,ol.checks{padding-left:14px}.row .tm{display:none}\
			details>summary.row{grid-template-columns:auto 1fr auto}}
			""";

	static String render(RunSummary s) {
		StringBuilder b = new StringBuilder(16_384);
		b.append("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">")
				.append("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">")
				.append("<title>Juno kit results: ").append(esc(s.hostTitle())).append("</title><style>").append(CSS)
				.append("</style></head><body><main>\n");

		b.append("<header><span class=\"eyebrow\">").append(esc(s.heading())).append("</span><h1>")
				.append(esc(s.hostTitle())).append("</h1><p class=\"muted\">").append(esc(s.when())).append(" &middot; Juno ")
				.append("<span class=\"mono\">").append(esc(s.juno())).append("</span></p></header>\n");

		tiles(b, s);
		if (!s.attention().isEmpty()) {
			b.append("<div class=\"attention\" role=\"note\"><h2>Needs attention</h2><ul>");
			for (String a : s.attention())
				b.append("<li>").append(esc(a)).append("</li>");
			b.append("</ul></div>\n");
		}

		b.append("<dl class=\"host\">");
		for (RunSummary.HostLine h : s.host())
			b.append("<div><dt>").append(esc(h.label())).append("</dt><dd>").append(esc(h.value())).append("</dd></div>");
		b.append("</dl>\n");

		if (!s.checks().isEmpty()) {
			b.append("<section><h2>Checks</h2><div class=\"probes\">");
			for (RunSummary.Entry e : s.checks())
				entry(b, e);
			b.append("</div></section>\n");
		}
		if (!s.readings().isEmpty()) {
			b.append("<section><h2>Measurements</h2><div class=\"probes\">");
			for (RunSummary.Entry e : s.readings())
				entry(b, e);
			b.append("</div></section>\n");
		}
		for (RunSummary.Table t : s.tables())
			table(b, t);

		if (!s.skipped().isEmpty()) {
			b.append("<section><h2>Not run on this machine</h2>");
			for (RunSummary.SkipGroup g : s.skipped()) {
				b.append("<p><b>").append(esc(capitalized(g.reason()))).append("</b> <span class=\"muted\">(")
						.append(g.ids().size()).append(g.ids().size() == 1 ? " probe" : " probes")
						.append(")</span></p><div class=\"chips\">");
				for (int i = 0; i < g.ids().size(); i++)
					b.append("<span class=\"chip\" title=\"").append(esc(g.ids().get(i))).append("\">")
							.append(esc(g.titles().get(i))).append("</span>");
				b.append("</div>");
			}
			b.append("</section>\n");
		}

		b.append("<p class=\"foot\">Raw data: <span class=\"mono\">probes/&lt;id&gt;.json</span>; logs: ")
				.append("<span class=\"mono\">probes/&lt;id&gt;.log</span>, in this folder and in the results zip. ")
				.append("Nothing was uploaded.</p>\n</main></body></html>\n");
		return b.toString();
	}

	private static void tiles(StringBuilder b, RunSummary s) {
		RunSummary.Counts c = s.counts();
		b.append("<div class=\"tiles\" aria-label=\"").append(esc(s.verdict())).append("\">");
		if (!s.checks().isEmpty()) {
			tile(b, "t-pass", c.passed(), c.passed() == 1 ? "check passed" : "checks passed");
			tile(b, c.failed() > 0 ? "t-fail" : "t-skip", c.failed(), c.failed() == 1 ? "check failed" : "checks failed");
		}
		if (!s.readings().isEmpty())
			tile(b, c.noisy() > 0 ? "t-warn" : "t-done", c.measured(), (c.measured() == 1 ? "measurement" : "measurements")
					+ (c.noisy() > 0 ? ", " + c.noisy() + " noisy" : ", all stable"));
		if (c.errors() > 0)
			tile(b, "t-fail", c.errors(), "crashed or timed out");
		if (c.notRun() > 0)
			tile(b, "t-warn", c.notRun(), "selected, did not run");
		if (c.skipped() > 0)
			tile(b, "t-skip", c.skipped(), "not run on this machine");
		b.append("</div>\n");
	}

	private static void tile(StringBuilder b, String cls, int n, String label) {
		b.append("<div class=\"tile ").append(cls).append("\"><b>").append(n).append("</b><small>").append(esc(label))
				.append("</small></div>");
	}

	private static void entry(StringBuilder b, RunSummary.Entry e) {
		String note = note(e);
		boolean expandable = !e.checks().isEmpty() || !note.isEmpty();
		String head = pill(e.status()) + "<span class=\"t\">" + esc(e.title())
				+ (e.checks().isEmpty() ? "" : "<span class=\"sub\">" + e.passedChecks() + "/" + e.checks().size() + "</span>")
				+ "</span><span class=\"tm\">" + esc(e.time()) + "</span>";
		if (!expandable) {
			b.append("<div class=\"row\">").append(head).append("</div>");
			return;
		}
		b.append("<details").append(e.bad() ? " open" : "").append("><summary class=\"row\">").append(head)
				.append("</summary>");
		if (!note.isEmpty())
			b.append("<p class=\"note\">").append(esc(note)).append("</p>");
		if (!e.checks().isEmpty()) {
			b.append("<ol class=\"checks\">");
			for (RunSummary.CheckLine c : e.checks())
				b.append("<li><span class=\"").append(c.passed() ? "ok\">ok" : "no\">FAIL").append("</span><span>")
						.append(esc(c.name()))
						.append(c.detail().isEmpty() ? "" : " <span class=\"d\">" + esc(clip(c.detail(), 400)) + "</span>")
						.append("</span></li>");
			b.append("</ol>");
		}
		b.append("</details>");
	}

	private static String note(RunSummary.Entry e) {
		ProbeOutcome o = e.outcome();
		if (o == null)
			return "The run stopped before this probe.";
		StringBuilder n = new StringBuilder();
		if (o.attempts() > 1)
			n.append("Re-run ").append(RunSummary.times(o.attempts() - 1)).append(": ")
					.append(RunSummary.reRunReasons(o.note())).append(". ");
		else if (!o.note().isEmpty())
			n.append(o.note()).append(' ');
		if (o.ownGpuPeakMiB() > 0)
			n.append("GPU memory peak ").append(o.ownGpuPeakMiB()).append(" MiB. ");
		if (o.otherCpuShare() > 0 || !o.otherLoad().equals(OtherLoad.NONE))
			n.append("Other programs ").append(OtherLoad.amounts(o.otherCpuShare(), o.otherLoad(), false)).append(". ");
		return n.toString().trim();
	}

	private static void table(StringBuilder b, RunSummary.Table t) {
		b.append("<section><h3>").append(esc(t.title())).append("</h3><div class=\"tbl\"><table><thead><tr>");
		for (String c : t.columns())
			b.append("<th>").append(esc(c)).append("</th>");
		b.append("</tr></thead><tbody>");
		for (List<String> row : t.rows()) {
			b.append("<tr>");
			for (String c : row)
				b.append("<td>").append(esc(c)).append("</td>");
			b.append("</tr>");
		}
		b.append("</tbody></table></div>");
		if (!t.note().isEmpty())
			b.append("<p class=\"foot\">").append(esc(t.note())).append("</p>");
		b.append("</section>\n");
	}

	private static String pill(String status) {
		String cls = switch (status) {
		case ProbeOutcome.PASS -> "p-pass";
		case ProbeOutcome.DONE -> "p-done";
		case ProbeOutcome.NOISY -> "p-warn";
		case RunSummary.NOT_RUN -> "p-skip";
		default -> "p-fail";
		};
		return "<span class=\"pill " + cls + "\">" + esc(status) + "</span>";
	}

	private static String capitalized(String s) {
		return s.isEmpty() ? s : Character.toUpperCase(s.charAt(0)) + s.substring(1);
	}

	private static String clip(String s, int max) {
		return s.length() <= max ? s : s.substring(0, max - 3) + "...";
	}

	static String esc(String s) {
		if (s == null)
			return "";
		return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
	}
}
