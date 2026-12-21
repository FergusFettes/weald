"""`weald bench`: run every suite on synthetic ground, write one results table and a summary."""

from __future__ import annotations

import datetime as dt
import html
import time
from pathlib import Path

import pandas as pd

from . import agreement, convergence, invariants
from .common import Collector

SUITES = {"invariants": invariants, "convergence": convergence, "agreement": agreement}


def run(out: Path | None = None, quick: bool = False, only: list[str] | None = None) -> Path:
    out = Path(out or Path("out/bench") / dt.date.today().isoformat())
    out.mkdir(parents=True, exist_ok=True)
    col = Collector()
    times = {}
    for name in ["invariants", "convergence", "agreement"]:
        if only and name not in only:
            continue
        t = time.perf_counter()
        SUITES[name].run_all(col, quick)
        times[name] = time.perf_counter() - t
        print(f"{name}: {times[name]:.0f} s", flush=True)
    if not only or "invariants" in only:
        invariants.no_negative(col)
    df = pd.DataFrame([r.row() for r in col.results])
    for c in ("value", "target"):
        df[c] = df[c].astype(str)
    df.to_parquet(out / "results.parquet", index=False)
    df.to_csv(out / "results.csv", index=False)
    for rule, g in col.gradients.items():
        g.to_csv(out / ("gradient.csv" if rule == "default" else f"gradient_{rule}.csv"), index=False)
    if col.prior_ranking is not None:
        col.prior_ranking.to_csv(out / "prior_ranking.csv", index=False)
    grid = col.gradients.get("default")
    md = summary(pd.DataFrame([r.row() for r in col.results]), times, grid, quick)
    (out / "summary.md").write_text(md)
    (out / "summary.html").write_text(to_html(md))
    print(f"wrote {out}/summary.md")
    return out


def _fmt(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def summary(df, times, grid, quick) -> str:
    L = [f"# weald bench {dt.date.today().isoformat()}{' (quick)' if quick else ''}", ""]
    L.append("Runtime: " + ", ".join(f"{k} {v:.0f} s" for k, v in times.items()) + f"; total {sum(times.values()):.0f} s.")
    L.append("")
    for kind, title in (("invariant", "Invariants (must hold exactly)"), ("convergence", "Convergence (numerical, against a limit)"),
                        ("agreement", "Agreement and patterns (measured, with seed-to-seed spread)")):
        d = df[df["kind"] == kind]
        if d.empty:
            continue
        L += [f"## {title}", ""]
        if kind != "agreement":
            ok = d["passed"].fillna(False).astype(bool)
            judged = d["passed"].notna()
            L.append(f"{int(ok.sum())} of {int(judged.sum())} judged checks pass; {int((d['status'] == 'failed').sum())} suites failed to run.")
            L.append("")
            L.append("| suite | case | metric | value | target | tol | pass | note |")
            L.append("|---|---|---|---|---|---|---|---|")
            for r in d.itertuples():
                p = "–" if r.passed is None or pd.isna(r.passed) else ("yes" if r.passed else "**no**")
                if r.status == "failed":
                    p = "**failed to run**"
                L.append(f"| {r.suite} | {r.case} | {r.metric} | {_fmt(r.value)} | {_fmt(r.target)} | {_fmt(r.tol)} | {p} | {r.note} |")
        else:
            L.append("| suite | case | metric | a | b | value | seed sd | n | note |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in d.itertuples():
                v = "**failed to run**" if r.status == "failed" else _fmt(r.value)
                L.append(f"| {r.suite} | {r.case} | {r.metric} | {_fmt(r.a)} | {_fmt(r.b)} | {v} | {_fmt(r.spread)} | {_fmt(r.n)} | {r.note} |")
        L.append("")
    if grid is not None:
        L += ["## Gradient grid", "", "Basal area (m2/ha) and dominant taxon after the run, mean of seeds; rows t_mean, columns precip.", ""]
        for depth, gd in grid.groupby("soil_depth"):
            L.append(f"Soil depth {depth} m")
            L.append("")
            precs = sorted(gd["precip"].unique())
            L.append("| t_mean \\ precip | " + " | ".join(f"{p:g}" for p in precs) + " |")
            L.append("|---|" + "---|" * len(precs))
            for t, gt in gd.groupby("t_mean"):
                cells = []
                for p in precs:
                    r = gt[gt["precip"] == p].iloc[0]
                    ts = "" if pd.isna(r["t_ss"]) else f", ss {r['t_ss']:.0f} yr"
                    cells.append(f"{r['ba']:.0f} {r['dominant']}{ts}")
                L.append(f"| {t:g} | " + " | ".join(cells) + " |")
            L.append("")
    return "\n".join(L)


def to_html(md: str) -> str:
    rows, out, in_table = md.splitlines(), [], False
    for line in rows:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table>")
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{html.escape(c).replace('**', '')}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line:
            out.append(f"<p>{html.escape(line)}</p>")
    if in_table:
        out.append("</table>")
    css = "body{font:14px system-ui;margin:2em;max-width:1400px}table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #ccc;padding:3px 6px;font-size:12px}th{background:#f3f3f3}"
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>weald bench</title><style>{css}</style></head><body>{''.join(out)}</body></html>"
