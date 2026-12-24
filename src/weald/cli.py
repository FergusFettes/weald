"""weald command line: bench, audit, provenance, cards."""

from __future__ import annotations

import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="weald")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run the synthetic benchmark suites")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--full", action="store_true", help="every variant, independent suites in parallel")
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--threads", type=int, default=4, help="XLA threads per worker")
    b.add_argument("--out")
    b.add_argument("--only", nargs="*", choices=["invariants", "convergence", "agreement"])
    b.add_argument("--preset", help="a candidate from bench.common.PRESETS, applied under every runner")
    a = sub.add_parser("audit", help="check a recipe against the taxon library; list priors")
    a.add_argument("recipe", nargs="?", default="forclim-like")
    k = sub.add_parser("cards", help="run the checks and print the scorecards")
    k.add_argument("only", nargs="*", help="cards or checks, such as 2 or 2.1; all if left out")
    k.add_argument("--checks", default="checks")
    k.add_argument("--slow", action="store_true", help="run those over a minute too")
    k.add_argument("--no-save", action="store_true")
    v = sub.add_parser("provenance", help="write rule, constant and trait provenance tables for a recipe")
    v.add_argument("--recipe", default="forclim-like")
    v.add_argument("--out", default="out/provenance")
    args = ap.parse_args(argv)
    if args.cmd == "cards":
        import sys
        from pathlib import Path

        from .cards import cards

        sys.exit(cards(Path(args.checks).resolve(), args.only, args.slow, not args.no_save))
    if args.cmd == "bench":
        import os

        from .bench.common import PRESETS
        from .bench.run import run

        if args.preset:
            if args.preset not in PRESETS:
                raise SystemExit(f"--preset from {list(PRESETS)}")
            os.environ["WEALD_PRESET"] = args.preset
        run(args.out, quick=args.quick, only=args.only, full=args.full, workers=args.workers, threads=args.threads)
    elif args.cmd == "audit":
        from .run import recipe as R
        from .taxa.library import load

        rec = R.load(args.recipe)
        rep = R.check(rec, load(rec.get("taxa", "british15")))
        print(json.dumps(rep, indent=1))
        n = sum(len(v) for v in rep["priors"].values())
        print(f"{len(rep['errors'])} errors; {n} (taxon, trait) pairs rest on a prior")
    elif args.cmd == "provenance":
        from pathlib import Path

        from . import provenance as P
        from .run import recipe as R
        from .taxa.library import load

        gaps = {k: v for k, v in P.missing().items() if v}
        if gaps:
            raise SystemExit(f"no provenance record for: {gaps}")
        rec = R.load(args.recipe)
        tabs = P.tables(rec, load(rec.get("taxa", "british15")))
        out = Path(args.out) / args.recipe
        out.mkdir(parents=True, exist_ok=True)
        for k, df in tabs.items():
            df.to_csv(out / f"{k}.csv", index=k == "count")
        (out / "provenance.md").write_text(P.markdown(tabs, args.recipe))
        print(tabs["count"].to_string())
        print(f"wrote {out}/provenance.md")


if __name__ == "__main__":
    main()
