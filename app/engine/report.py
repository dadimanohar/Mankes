"""Self-contained HTML report (charts embedded as images)."""
from __future__ import annotations

import base64
import html
import io

from .quality import FORMULAS


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, transparent=False, facecolor="white", bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def write_report(s, path: str):
    figs = s.figures()
    b, a = s.scores["before"], s.scores["after"]
    e = html.escape

    def img(key, alt):
        return f'<img alt="{e(alt)}" src="data:image/png;base64,{_png(figs[key])}">' if key in figs else ""

    rows = "".join(
        f"<tr><td>{e(k)}</td><td>{b['components'][k]:.0f}</td><td>{a['components'][k]:.0f}</td>"
        f"<td class='m'>{e(FORMULAS[k])}</td></tr>" for k in b["components"])
    steps = "".join(
        f"<tr><td>{e(l['title'])}</td><td>{e(l['detail'])}</td><td>{l['rows_before']:,} → {l['rows_after']:,}</td>"
        f"<td>{l['cols_before']} → {l['cols_after']}</td></tr>"
        for st in ("clean", "prepare") for l in s.logs[st])
    bench = ""
    if s.bench and s.bench["results"]:
        def fmt(v):
            return "" if v != v or abs(v) == float("inf") else "%.3f" % v
        br = "".join(
            "<tr><td>%s%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                e(r["name"]), " (best)" if r["name"] == s.bench["best"] else "", e(r["metric"]),
                fmt(r["score"]), e(r["extra"])) for r in s.bench["results"])
        bench = ("<h2>Algorithm suggestions</h2>" + img("benchmark", "Benchmark")
                 + "<table><tr><th>Algorithm</th><th>Metric</th><th>Score</th><th>Note</th></tr>" + br
                 + "</table><p class='m'>" + e(s.bench["caveat"]) + "</p>")
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Data quality report</title>
<style>
body{{font:14px/1.55 "Segoe UI",system-ui,sans-serif;color:#1e293b;max-width:880px;margin:32px auto;padding:0 20px;background:#f6f8fb}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:32px 0 10px}} .m{{color:#64748b;font-size:12.5px}}
img{{max-width:100%;background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:8px;box-sizing:border-box}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e8f0;border-radius:10px;font-size:13px}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #eef2f7;vertical-align:top}} th{{color:#64748b;font-weight:600}}
.score{{display:flex;gap:28px;align-items:baseline;margin:12px 0}} .score b{{font-size:40px}}
</style>
<h1>Data quality report</h1>
<div class="m">Task: {e(s.task)} · Target: {e(s.target or 'none')} · Algorithm: {e(s.algo_name)}</div>
<div class="score"><span class="m">Before</span><b style="color:#9c9c9c">{b['overall']:.0f}</b>
<span class="m">After</span><b style="color:#257de0">{a['overall']:.0f}</b><span class="m">out of 100</span></div>
<p>{e(s.summary or s.local_summary())}</p>
{img('gauges', 'Score before and after')}
<h2>Score breakdown</h2>{img('components', 'Components')}
<table><tr><th>Component</th><th>Before</th><th>After</th><th>How it is measured</th></tr>{rows}</table>
<h2>Missing values</h2>{img('missing', 'Missing values')}
<h2>Distributions</h2>{img('distributions', 'Distributions')}
<h2>What changed</h2>{img('changes', 'Changes')}
<table><tr><th>Step</th><th>Result</th><th>Rows</th><th>Columns</th></tr>{steps}</table>
{bench}
</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
