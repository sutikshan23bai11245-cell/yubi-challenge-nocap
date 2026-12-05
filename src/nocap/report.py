"""Self-contained HTML report (inline SVG charts, no network needed) + metrics.json."""
from __future__ import annotations

import html
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .engine import LEVELS  # noqa: E402

BG, PANEL, INK, MUTED = "#0b0b10", "#14141c", "#f3f1ea", "#8b8a99"
LIME, PINK, CYAN, AMBER = "#c6ff3d", "#ff4fd8", "#4fe3ff", "#ffb547"
METHOD_STYLE = {
    "split_conformal": ("Split conformal (baseline)", MUTED),
    "cqr": ("CQR", CYAN),
    "nocap_weighted_mondrian_cqr": ("NoCap: weighted Mondrian CQR", LIME),
}


def _style(ax, fig):
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_color("#3a3a48")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(color=(1, 1, 1, 0.07), lw=0.6)
    ax.set_axisbelow(True)


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


def fan_chart(ev: dict) -> str:
    vals, ys = ev["_plot"]["vals"], ev["_plot"]["ys"]
    rng = np.random.default_rng(1)
    idx = np.sort(rng.choice(len(vals), min(70, len(vals)), replace=False))
    order = idx[np.argsort(vals["spread_bps"].to_numpy()[idx])]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 3.9))
    _style(ax, fig)
    for lv, a in zip(sorted(LEVELS, reverse=True), [0.16, 0.26, 0.38, 0.55]):
        t = int(lv * 100)
        ax.vlines(x, vals[f"spread_lo_{t}"].to_numpy()[order], vals[f"spread_hi_{t}"].to_numpy()[order],
                  color=LIME, alpha=a, lw=5, label=f"{t}% band")
    ax.scatter(x, vals["spread_bps"].to_numpy()[order], s=9, color=INK, zorder=3, label="NoCap mark")
    cov = (ys[order] >= vals["spread_lo_90"].to_numpy()[order]) & (ys[order] <= vals["spread_hi_90"].to_numpy()[order])
    ax.scatter(x[cov], ys[order][cov], s=16, marker="x", color=CYAN, zorder=4, label="hidden truth (inside 90%)")
    ax.scatter(x[~cov], ys[order][~cov], s=26, marker="x", color=PINK, zorder=4, label="hidden truth (outside 90%)")
    ax.set_yscale("log")
    ax.set_ylabel("z-spread over G-Sec (bps, log)")
    ax.set_xlabel("70 random untraded bonds, sorted by NoCap mark")
    ax.set_xticks([])
    leg = ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
    for t in leg.get_texts():
        t.set_color(INK)
    return _svg(fig)


def calibration_chart(ev: dict) -> str:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    _style(ax, fig)
    ax.plot([0.45, 1], [0.45, 1], ls="--", color=MUTED, lw=1, label="perfect")
    for m, (name, col) in METHOD_STYLE.items():
        rows = [r for r in ev["calibration"] if r["method"] == m]
        ax.plot([r["level"] for r in rows], [r["coverage"] for r in rows], marker="o", color=col,
                lw=2.2 if "nocap" in m else 1.4, label=name)
    ax.set_xlabel("promised coverage")
    ax.set_ylabel("coverage of the hidden truth")
    ax.set_xlim(0.45, 1)
    ax.set_ylim(0.4, 1)
    leg = ax.legend(fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    return _svg(fig)


def bucket_chart(ev: dict) -> str:
    rows = {r["method"]: r for r in ev["calibration"] if r["level"] == 0.9}
    buckets = [k[9:-1] for k in rows["cqr"] if k.startswith("coverage[")]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    _style(ax, fig)
    w = 0.26
    for i, (m, (name, col)) in enumerate(METHOD_STYLE.items()):
        v = [rows[m][f"coverage[{b}]"] for b in buckets]
        bars = ax.bar(np.arange(len(buckets)) + (i - 1) * w, v, w * 0.92, color=col,
                      label=name.split(":")[0].replace(" (baseline)", ""))
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 0.01, f"{val:.0%}", ha="center",
                    fontsize=7.5, color=INK)
    ax.axhline(0.9, color=PINK, ls="--", lw=1, label="90% promise")
    ax.set_xticks(np.arange(len(buckets)), [f"{b}\n(n={ev['bucket_counts'][b]})" for b in buckets])
    ax.set_ylim(0.6, 1.1)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("90% interval coverage")
    leg = ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=4)
    for t in leg.get_texts():
        t.set_color(INK)
    return _svg(fig)


def drift_chart(dr: dict) -> str:
    p = dr["_plot"]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    _style(ax, fig)
    x = np.arange(len(p["static"]))
    ax.axvspan(p["shock"], len(x), color=PINK, alpha=0.07)
    ax.axvline(p["shock"], color=PINK, lw=1)
    ax.text(p["shock"] + 15, 0.18, "regime shift: spreads x1.35", color=PINK, fontsize=9)
    ax.plot(x, p["static"], color=MUTED, lw=1.6, label="static conformal")
    ax.plot(x, p["aci"], color=LIME, lw=2.2, label="NoCap adaptive conformal (ACI)")
    ax.axhline(dr["target"], color=CYAN, ls="--", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("rolling 90% coverage")
    ax.set_xlabel("live trades after the valuation date (in order)")
    leg = ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    for t in leg.get_texts():
        t.set_color(INK)
    return _svg(fig)


def _pct(x):
    return f"{x * 100:.1f}%"


def build_report(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ev, dr, lat = result.get("eval"), result.get("drift"), result["latency"]
    vals = result["valuations"]

    metrics = {k: v for k, v in result.items() if k not in ("valuations", "engine")}
    for k in ("eval", "drift"):
        if k in metrics:
            metrics[k] = {kk: vv for kk, vv in metrics[k].items() if kk != "_plot"}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    vals.to_csv(out_dir / "valuations.csv", index=False, float_format="%.6f")

    cards, sections = [], []
    if ev:
        acc = ev["accuracy"]
        base, ours = acc["matrix_pricing"]["mae_bps"], acc["nocap_blend"]["mae_bps"]
        c90 = {r["method"]: r for r in ev["calibration"] if r["level"] == 0.9}
        low = "coverage[BBB+ & below]"
        cards += [
            (f"-{(1 - ours / base) * 100:.0f}%", "mark error vs matrix pricing",
             f"{ours:.1f} bps MAE vs {base:.1f} bps"),
            (_pct(c90["nocap_weighted_mondrian_cqr"]["coverage"]), "90% bands that actually hit",
             "on hidden truth for untraded bonds"),
            (_pct(c90["nocap_weighted_mondrian_cqr"][low]), "coverage for BBB+ & below",
             f"naive split conformal: {_pct(c90['split_conformal'][low])}"),
        ]
    if dr:
        cards.append((_pct(dr["aci_post"]), "coverage after a spread shock",
                      f"static intervals crash to {_pct(dr['static_post'])}"))
    cards.append((f"{lat['batch_valuation_bonds_per_s']:,.0f}/s", "bonds valued per second",
                  f"z-spread solve p50 {lat['z_spread_solve_us']['p50']:.0f} µs"))
    cards_html = "".join(f'<div class="card glass{" hero" if i == 0 else ""}"><div class="big">{html.escape(a)}</div>'
                         f'<div class="lbl">{html.escape(b)}</div><div class="sub">{html.escape(c)}</div></div>'
                         for i, (a, b, c) in enumerate(cards))

    if ev:
        acc_rows = "".join(
            f"<tr class='{'hl' if k == 'nocap_blend' else ''}'><td>{k.replace('_', ' ')}</td>"
            f"<td>{v['mae_bps']:.1f}</td><td>{v['rmse_bps']:.1f}</td><td>{v['median_ape_pct']:.1f}%</td></tr>"
            for k, v in acc.items())
        cal_rows = "".join(
            f"<tr class='{'hl' if 'nocap' in r['method'] else ''}'><td>{int(r['level']*100)}%</td>"
            f"<td>{METHOD_STYLE[r['method']][0]}</td><td>{_pct(r['coverage'])}</td>"
            f"<td>{r['median_width_bps']:.0f}</td>"
            + "".join(f"<td>{_pct(r[k])}</td>" for k in r if k.startswith("coverage["))
            + "</tr>" for r in ev["calibration"])
        grade_rows = "".join(f"<tr><td><span class='g g{g}'>{g}</span></td><td>{d['n']}</td>"
                             f"<td>{d['mae_bps']:.1f}</td><td>{_pct(d['coverage_90'])}</td></tr>"
                             for g, d in ev["by_grade"].items())
        sections.append(f"""
<section><h2>01 · The receipts <span>marks + bands vs hidden truth</span></h2>
<p>Every lime bar is a NoCap price band for a bond that <b>did not trade</b>. Crosses are the true
spreads, which the model never saw. Pink crosses fall outside the 90% band, and there should be about 1 in 10 of them.</p>
<div class="panel wide">{fan_chart(ev)}</div></section>
<section><h2>02 · Calibration <span>is the 90% promise kept?</span></h2>
<div class="row"><div class="panel">{calibration_chart(ev)}</div><div class="panel">{bucket_chart(ev)}</div></div>
<p>Untraded bonds skew small and low-rated, so a plain residual band misses most often on the riskiest
names. NoCap reweights calibration bonds by how much they look like untraded ones (likelihood-ratio weights) and
calibrates each rating bucket on its own.</p>
<table><tr><th>Level</th><th>Method</th><th>Coverage</th><th>Median width (bps)</th>
{''.join(f'<th>{k[9:-1]}</th>' for k in ev['calibration'][0] if k.startswith('coverage['))}</tr>{cal_rows}</table>
</section>
<section><h2>03 · Accuracy <span>point marks on {ev['n_eval_bonds']} untraded bonds</span></h2>
<div class="row"><table><tr><th>Model</th><th>MAE (bps)</th><th>RMSE (bps)</th><th>Median APE</th></tr>{acc_rows}</table>
<table><tr><th>Grade</th><th>Bonds</th><th>MAE (bps)</th><th>90% coverage</th></tr>{grade_rows}</table></div>
<p>Price MAE: <b>{acc['nocap_blend']['price_mae']:.3f}</b> per 100 face · 90% interval score:
<b>{ev['interval_score_90_bps']:.1f} bps</b> (lower is better) · price-band coverage: <b>{_pct(ev['price_coverage_90'])}</b>.
The confidence grade tracks the error: A-grade marks really are tighter.</p></section>""")
    if dr:
        sections.append(f"""
<section><h2>04 · When the market flips <span>online recalibration</span></h2>
<div class="panel wide">{drift_chart(dr)}</div>
<p>We replay {dr['n_stream_trades']:,} later trades. Halfway through, every spread jumps by 35%. Frozen intervals drop
from {_pct(dr['static_pre'])} to <b class="pink">{_pct(dr['static_post'])}</b> coverage. Adaptive conformal inference
widens after each miss and gets back to <b class="lime">{_pct(dr['aci_post_last_half'])}</b>, with no retraining.</p></section>""")
    if "robustness" in result:
        rows = result["robustness"] + result.get("stress", [])
        rr = "".join(f"<tr><td>{r['seed']}{' (stress: sparse + 5% fat-fingers)' if 'n_issuers' in r else ''}</td>"
                     f"<td>{r['n_eval']}</td><td>{r['mae_bps']:.1f}</td>"
                     + "".join(f"<td>{_pct(r[f'cov_{int(lv*100)}'])}</td>" for lv in LEVELS) + "</tr>" for r in rows)
        sections.append(f"""
<section><h2>05 · Out-of-sample <span>fresh universes the model never saw</span></h2>
<table><tr><th>Universe seed</th><th>Eval bonds</th><th>MAE (bps)</th>
{''.join(f'<th>cov@{int(lv*100)}</th>' for lv in LEVELS)}</tr>{rr}</table></section>""")
    lat_rows = "".join(f"<tr><td>{k.replace('_us', ' (µs)').replace('_ms', ' (ms)').replace('_', ' ')}</td><td>{v['p50']:.2f}</td><td>{v['p99']:.2f}</td></tr>"
                       for k, v in lat.items() if isinstance(v, dict))
    audit = result["trade_audit"]
    sections.append(f"""
<section><h2>06 · Engine room <span>latency + data hygiene</span></h2>
<div class="row"><table><tr><th>Stage</th><th>p50</th><th>p99</th></tr>{lat_rows}</table>
<table><tr><th>Trade tape</th><th>Count</th></tr>{''.join(f'<tr><td>{k.replace("_", " ")}</td><td>{v:,}</td></tr>' for k, v in audit.items())}</table></div>
<p>Batch: {lat['batch_valuation_bonds_per_s']:,.0f} bonds/s over {lat['batch_size']:,} bonds.</p></section>""")
    sample = vals.sort_values("spread_bps").iloc[np.linspace(0, len(vals) - 1, 14).astype(int)]
    vrows = "".join(
        f"<tr><td class='mono'>{r.bond_id}</td><td>{r.rating}</td><td>{html.escape(r.sector)}</td>"
        f"<td>{r.spread_bps:.0f}</td><td>{r.spread_lo_90:.0f} to {r.spread_hi_90:.0f}</td>"
        f"<td><b>{r.clean_price:.3f}</b></td><td>{r.price_lo_90:.3f} to {r.price_hi_90:.3f}</td>"
        f"<td><span class='g g{r.confidence_grade}'>{r.confidence_grade}</span> {html.escape(r.vibe)}</td>"
        f"<td class='mono small'>{html.escape(r.receipts)}</td></tr>" for r in sample.itertuples())
    sections.append(f"""
<section><h2>07 · Sample marks <span>full file: valuations.csv</span></h2>
<table class="vals"><tr><th>Bond</th><th>Rating</th><th>Sector</th><th>Spread</th><th>90% spread</th>
<th>Clean px</th><th>90% price</th><th>Grade</th><th>Receipts (nearest traded comps)</th></tr>{vrows}</table></section>""")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NoCap · valuation report</title>
<style>
:root{{--bg:{BG};--panel:{PANEL};--ink:{INK};--muted:{MUTED};--lime:{LIME};--pink:{PINK};--cyan:{CYAN}}}
*{{box-sizing:border-box}}
body{{margin:0;color:var(--ink);background:#09090b;min-height:100vh;
font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}}
body::before{{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
background:radial-gradient(40vw 40vw at 8% 4%,rgba(198,255,61,.16),transparent 70%),
radial-gradient(45vw 45vw at 95% 18%,rgba(255,79,216,.15),transparent 70%),
radial-gradient(50vw 50vw at 60% 95%,rgba(79,227,255,.13),transparent 70%),
radial-gradient(35vw 35vw at 15% 70%,rgba(139,92,246,.14),transparent 70%)}}
.wrap{{max-width:1120px;margin:0 auto;padding:48px 24px 80px}}
.glass,.panel,table{{background:rgba(255,255,255,.055);-webkit-backdrop-filter:blur(16px) saturate(140%);
backdrop-filter:blur(16px) saturate(140%);border:1px solid rgba(255,255,255,.12);
border-top-color:rgba(255,255,255,.26);border-left-color:rgba(255,255,255,.2);box-shadow:0 8px 32px rgba(0,0,0,.35)}}
.tag{{display:inline-block;font:600 11px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;text-transform:uppercase;
color:#09090b;background:var(--lime);padding:6px 9px;border-radius:99px;box-shadow:0 0 24px rgba(198,255,61,.45)}}
h1{{font-size:clamp(44px,8vw,96px);line-height:.9;letter-spacing:-.045em;margin:18px 0 8px;font-weight:800}}
h1 em{{font-style:normal;color:var(--lime);text-shadow:0 0 40px rgba(198,255,61,.35)}}
.lead{{font-size:19px;color:rgba(248,250,252,.7);max-width:720px}}.lead b{{color:var(--ink)}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);grid-auto-rows:minmax(132px,auto);gap:16px;margin:34px 0 10px}}
.card{{border-radius:24px;padding:22px 24px;display:flex;flex-direction:column;justify-content:flex-end}}
.card.hero{{grid-column:span 2;grid-row:span 2;justify-content:space-between;
background:linear-gradient(135deg,rgba(198,255,61,.14),rgba(255,255,255,.04) 55%)}}
.card.hero .big{{font-size:clamp(64px,9vw,112px);line-height:.9}}.card.hero .lbl{{font-size:20px}}
.card.hero .sub{{font-size:15px}}
@media(max-width:820px){{.cards{{grid-template-columns:1fr 1fr}}.card.hero{{grid-row:span 1}}}}
.big{{font-size:34px;font-weight:800;letter-spacing:-.03em;color:var(--lime)}}
.card:nth-child(2) .big{{color:var(--cyan)}}.card:nth-child(4) .big{{color:var(--pink)}}
.lbl{{font-weight:600;margin-top:4px;letter-spacing:-.01em}}.sub{{color:rgba(248,250,252,.62);font-size:13px}}
section{{margin-top:64px}}h2{{font-size:26px;letter-spacing:-.02em;margin:0 0 12px}}
h2 span{{font:500 12px ui-monospace,Menlo,monospace;color:var(--muted);text-transform:uppercase;letter-spacing:.1em;margin-left:10px}}
p{{color:rgba(248,250,252,.74);max-width:860px}}b.lime{{color:var(--lime)}}b.pink{{color:var(--pink)}}
.panel{{border-radius:24px;padding:16px;overflow:hidden}}
.panel svg{{width:100%;height:auto;display:block}}.row{{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}}
@media(max-width:820px){{.row{{grid-template-columns:1fr}}}}
table{{width:100%;border-collapse:separate;border-spacing:0;font-size:13px;margin:12px 0;border-radius:18px;overflow:hidden}}
th{{text-align:left;color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em}}
th,td{{padding:10px 14px;border-bottom:1px solid rgba(255,255,255,.06)}}tr:last-child td{{border-bottom:0}}
tbody tr:hover td,tr:hover td{{background:rgba(255,255,255,.03)}}tr.hl td{{color:var(--lime);font-weight:600}}
.mono{{font-family:ui-monospace,Menlo,monospace}}.small{{font-size:11px;color:var(--muted)}}
.vals{{display:block;overflow-x:auto}}
.g{{display:inline-block;width:22px;text-align:center;border-radius:6px;font-weight:800;color:#09090b}}
.gA{{background:var(--lime)}}.gB{{background:var(--cyan)}}.gC{{background:#ffb547}}.gD{{background:var(--pink)}}
footer{{margin-top:64px;color:var(--muted);font-size:12px;border-top:1px solid rgba(255,255,255,.08);padding-top:18px}}
</style></head><body><div class="wrap">
<span class="tag">Yubi Engineering Challenge · Problem 2</span>
<h1>No<em>Cap</em>.</h1>
<p class="lead">Marks for bonds that <b>never trade</b>, each with a confidence band that is
<b>checked against the hidden truth</b> and comes with its receipts (the traded bonds that back it up).</p>
<div class="cards">{cards_html}</div>
{''.join(sections)}
<footer>Generated {stamp} · valuation date {result.get('valuation_date', '')} · synthetic INR corporate-bond universe
with hidden ground truth · every number on this page is recomputed by <span class="mono">make run</span>.</footer>
</div></body></html>"""
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
