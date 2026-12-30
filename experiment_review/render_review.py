"""Generate an offline, static decision-review card from the bundled synthetic result."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def render(data: dict) -> str:
    if data.get("scope") != "Synthetic fixed-horizon aggregate review; no launch or live data":
        raise ValueError("Only the documented synthetic fixture can be rendered.")
    controls = data["controls"]
    allocation = data["allocation"]
    inference = data["inference"]
    metrics = data["metrics"]
    if not metrics:
        raise ValueError("No interpreted synthetic results available.")
    esc = lambda value: html.escape(str(value))
    nums = [float(m[key]) * 100 for m in metrics for key in ("lower", "upper", "margin", "difference")]
    if not all(math.isfinite(v) for v in nums):
        raise ValueError("Nonfinite fixture")
    lo, hi = min(0.0, *nums), max(0.0, *nums)
    pad = max((hi-lo)*0.08, 0.1)
    lo, hi = lo-pad, hi+pad
    x = lambda v: 10 + 380 * (v*100-lo)/(hi-lo)
    rows = []
    for metric in metrics:
        label = esc(metric["name"])
        lower, upper, estimate, threshold = [metric[k] for k in ("lower", "upper", "difference", "margin")]
        if lower > estimate or upper < estimate:
            raise ValueError("Interval does not contain estimate")
        kind = metric["kind"]
        direction = "Benefit >" if kind == "benefit" else "Harm ≤"
        formatted = lambda v: f"{100*v:+.3f}"
        chart_title=f"{metric['name']}: estimate {formatted(estimate)} pp; interval {formatted(lower)} to {formatted(upper)} pp; {direction} {formatted(threshold)} pp."
        rows.append(f'''<article><div class="metric-head"><h2>{label}</h2><span class="badge">{esc(metric["assessment"])}</span></div>
<p class="numbers"><strong>{formatted(estimate)} pp</strong> · interval [{formatted(lower)}, {formatted(upper)}] pp</p>
<svg viewBox="0 0 400 42" role="img" aria-label="{esc(chart_title)}"><line x1="10" x2="390" y1="20" y2="20" stroke="#d0e2d8" stroke-width="1"/><line x1="{x(0):.2f}" x2="{x(0):.2f}" y1="5" y2="36" stroke="#7a8c83" stroke-dasharray="3 3"/><line x1="{x(threshold):.2f}" x2="{x(threshold):.2f}" y1="5" y2="36" stroke="#b76d24" stroke-width="2"/><line x1="{x(lower):.2f}" x2="{x(upper):.2f}" y1="20" y2="20" stroke="#0a735b" stroke-width="4" stroke-linecap="round"/><circle cx="{x(estimate):.2f}" cy="20" r="5" fill="#124137"/></svg>
<p>{esc(direction)} {100*threshold:.3f} pp · control {metric['control_events']:,} events, treatment {metric['treatment_events']:,} events</p></article>''')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Fixed-horizon experiment review | synthetic study</title>
<style>
:root{{--ink:#153631;--mut:#526c62;--green:#08745b;--line:#d4e2d8;--surface:#f3f7f2}}*{{box-sizing:border-box}}body{{margin:0;background:var(--surface);color:var(--ink);font:15px/1.55 system-ui,sans-serif}}main{{max-width:980px;margin:auto;padding:28px 18px}}h1,h2,p{{margin:0}}h1{{font-size:clamp(26px,4.7vw,46px);letter-spacing:-.04em;line-height:1.1}}h2{{font-size:18px}}header{{background:#133e36;color:white;padding:28px;border-radius:18px}}header p{{color:#d3e6dd;margin-top:10px}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.09em;font-weight:bold}}.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:16px 0}}.cards>div,article,section{{background:white;border:1px solid var(--line);border-radius:14px;padding:18px;min-width:0}}.cards span{{display:block;color:var(--mut);font-size:13px}}.cards strong{{font-size:24px;color:var(--green);overflow-wrap:anywhere}}article{{margin:12px 0}}.metric-head{{display:flex;gap:8px;flex-wrap:wrap;justify-content:space-between;align-items:center}}.badge{{color:#075d49;background:#e8f4ea;font-size:12px;font-weight:bold;padding:4px 8px;border-radius:9px}}.numbers{{margin-top:8px}}svg{{width:100%;height:auto;max-height:80px}}section{{margin:15px 0}}section p{{margin-top:8px;color:var(--mut)}}.legend{{font-size:13px;color:var(--mut)}}footer{{font-size:12px;color:var(--mut);padding:12px 0}}@media(max-width:560px){{main{{padding:14px 12px}}header{{padding:20px}}.cards{{grid-template-columns:1fr}}.cards>div,article,section{{padding:14px}}}}
</style></head><body><main><header><p class="eyebrow">Synthetic case study · fixed horizon</p><h1>Evidence before launch</h1><p><strong>{esc(data["decision"].replace("_"," ").title())}</strong> — not permission to launch.</p><p>{esc(data["reason"])}</p></header><div class="cards"><div><span>Control / treatment users</span><strong>{controls["control_users"]:,} / {controls["treatment_users"]:,}</strong></div><div><span>Exact allocation SRM p</span><strong>{allocation["srm_p_value"]:.3f}</strong></div><div><span>Family coverage at least</span><strong>{100*inference["family_confidence_at_least"]:.1f}%</strong></div></div><p class="legend">Common percentage-point scale from {lo:+.2f} to {hi:+.2f}; gray dashed = zero; amber = each predeclared margin; green = estimate and interval.</p>{''.join(rows)}<section><h2>Review boundaries</h2><p>{esc(inference["method"])}. One declared final read: {esc(controls["final_read"])}. These are synthetic counts, not measured customer outcomes. No causal proof, economic benefit, rollout decision or production guarantee. Guardrails use adverse event rates, so lower is better.</p></section><footer>Offline generated visual companion; see the separate tested Streamlit tab and methods in this branch. No network calls, account, deployment or real data.</footer></main></body></html>'''

def main():
    data = json.loads((HERE/"synthetic_result.json").read_text())
    (HERE/"fixed_horizon_review.html").write_text(render(data), encoding="utf-8")

if __name__ == "__main__":
    main()
