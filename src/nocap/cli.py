"""Command line: ``python -m nocap {generate,run,serve}``."""
from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .engine import LEVELS
from .market import DEFAULT_VALUATION_DATE, MarketConfig, generate_market, write_market

console = Console()
BANNER = "[bold #c6ff3d]NoCap[/] [dim]· illiquid bond marks with receipts · Yubi challenge P2[/]"


def cmd_generate(a) -> None:
    m = generate_market(MarketConfig(seed=a.seed))
    write_market(m, Path(a.out))
    console.print(f"[green]✓[/] wrote synthetic market (seed={a.seed}) to {a.out}: "
                  f"{len(m['bonds'])} bonds, {len(m['trades'])} prints, {len(m['stream'])} stream trades")


def cmd_run(a) -> None:
    from .evaluate import run_pipeline
    from .report import build_report

    t0 = time.perf_counter()
    console.print(Panel.fit(BANNER, border_style="#ff4fd8"))
    data = Path(a.data)
    if not (data / "bonds.csv").exists():
        console.print(f"[yellow]no inputs in {data}; generating the sample universe…[/]")
        write_market(generate_market(MarketConfig(seed=a.seed)), data)
    vd = date.fromisoformat(a.valuation_date)
    # default: 1 unseen universe + 1 stress universe (keeps `make run` well under 3 min
    # on a laptop); --full adds two more unseen universes; --fast skips them all.
    seeds = () if a.fast else ((101, 202, 303) if a.full else (101,))
    with console.status("[bold]valuing the untradeable…", spinner="dots"):
        res = run_pipeline(data, vd, robustness_seeds=seeds,
                           log=lambda m: console.print(f"  [#4fe3ff]›[/] {m}"))
    res["valuation_date"] = vd.isoformat()
    path = build_report(res, Path(a.out))

    ev, dr, lat = res.get("eval"), res.get("drift"), res["latency"]
    if ev:
        t = Table(title="Point accuracy on untraded bonds (vs hidden truth)", header_style="bold #c6ff3d")
        for c in ["model", "MAE bps", "RMSE bps", "median APE"]:
            t.add_column(c, justify="right" if c != "model" else "left")
        for k, v in ev["accuracy"].items():
            style = "bold #c6ff3d" if k == "nocap_blend" else None
            t.add_row(k, f"{v['mae_bps']:.1f}", f"{v['rmse_bps']:.1f}", f"{v['median_ape_pct']:.1f}%", style=style)
        console.print(t)
        t = Table(title="Interval coverage (promised → delivered)", header_style="bold #c6ff3d")
        t.add_column("method")
        for lv in LEVELS:
            t.add_column(f"{int(lv*100)}%", justify="right")
        t.add_column("BBB+ & below @90", justify="right")
        for m in ["split_conformal", "cqr", "nocap_weighted_mondrian_cqr"]:
            rows = [r for r in ev["calibration"] if r["method"] == m]
            r90 = next(r for r in rows if r["level"] == 0.9)
            t.add_row(m, *[f"{r['coverage']:.1%}" for r in rows], f"{r90['coverage[BBB+ & below]']:.1%}",
                      style="bold #c6ff3d" if "nocap" in m else None)
        console.print(t)
    if dr:
        console.print(f"[bold]Regime shift[/]: static coverage {dr['static_pre']:.1%} → "
                      f"[#ff4fd8]{dr['static_post']:.1%}[/]   ACI {dr['aci_pre']:.1%} → "
                      f"[#c6ff3d]{dr['aci_post']:.1%}[/]")
    for r in res.get("robustness", []) + res.get("stress", []):
        tag = " (stress)" if "n_issuers" in r else ""
        console.print(f"[bold]OOS seed {r['seed']}{tag}[/]: MAE {r['mae_bps']:.1f} bps · cov@90 {r['cov_90']:.1%}")
    console.print(f"[bold]Throughput[/]: {lat['batch_valuation_bonds_per_s']:,.0f} bonds/s · "
                  f"z-spread p50 {lat['z_spread_solve_us']['p50']:.0f} µs · "
                  f"single-bond valuation p50 {lat['single_bond_valuation_ms']['p50']:.1f} ms")
    console.print(Panel.fit(
        f"[bold #c6ff3d]done in {time.perf_counter() - t0:.1f}s[/]  →  {path}\n"
        f"[dim]{Path(a.out) / 'valuations.csv'} · {Path(a.out) / 'metrics.json'}[/]", border_style="#c6ff3d"))


def cmd_serve(a) -> None:
    import uvicorn

    from .api import create_app
    uvicorn.run(create_app(Path(a.data)), host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nocap", description="Illiquid bond valuation with calibrated uncertainty")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write a synthetic market with hidden truth")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="data/sample")
    g.set_defaults(func=cmd_generate)
    r = sub.add_parser("run", help="fit, value, evaluate, benchmark, write report")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="artifacts")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--valuation-date", default=DEFAULT_VALUATION_DATE.isoformat())
    r.add_argument("--fast", action="store_true", help="skip the out-of-sample universes")
    r.add_argument("--full", action="store_true", help="3 unseen universes + stress (benchmark mode)")
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("serve", help="REST API (FastAPI)")
    s.add_argument("--data", default="data/sample")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
