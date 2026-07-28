from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from jinja2 import Template


TEMPLATE = Template(
    """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>BMAD Chest anomaly benchmark</title>
<style>
body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}
table{border-collapse:collapse;width:100%}th,td{padding:.55rem;border-bottom:1px solid #ccd1d1;text-align:right}
th:first-child,td:first-child{text-align:left}img{max-width:100%}.note{background:#fff3cd;padding:1rem;border-radius:.4rem}
</style></head><body>
<h1>BMAD Chest anomaly benchmark</h1>
<p class="note">Image-level research benchmark only. BMAD Chest has no segmentation masks; heatmaps are qualitative and this is not a clinical diagnostic evaluation.</p>
<h2>Results</h2>{{ table }}
<h2>ROC and precision–recall</h2><img src="plots/roc_pr_curves.png" alt="ROC and PR curves">
<h2>Environment</h2><pre>{{ hardware }}</pre>
</body></html>"""
)


def build_report(artifact_root: Path) -> Path:
    metric_files = sorted(artifact_root.glob("*/full/metrics.json"))
    if not metric_files:
        metric_files = sorted(artifact_root.glob("*/pilot/metrics.json"))
    rows = []
    for path in metric_files:
        values = json.loads(path.read_text(encoding="utf-8"))
        values["model"] = path.parents[1].name
        rows.append(values)
    if not rows:
        raise FileNotFoundError("No model metric files found.")
    results = pd.DataFrame(rows).set_index("model")
    results.to_csv(artifact_root / "comparison.csv")
    hardware_path = artifact_root / "hardware.json"
    hardware = hardware_path.read_text(encoding="utf-8") if hardware_path.exists() else "{}"
    html = TEMPLATE.render(table=results.round(4).to_html(), hardware=hardware)
    target = artifact_root / "report.html"
    target.write_text(html, encoding="utf-8")
    return target

