"""weald command line: bench, audit."""

from __future__ import annotations

import argparse
import json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="weald")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run the synthetic benchmark suites")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out")
    b.add_argument("--only", nargs="*", choices=["invariants", "convergence", "agreement"])
    a = sub.add_parser("audit", help="check a recipe against the taxon library; list priors")
    a.add_argument("recipe", nargs="?", default="forclim-like")
    args = ap.parse_args(argv)
    if args.cmd == "bench":
        from .bench.run import run

        run(args.out, quick=args.quick, only=args.only)
    elif args.cmd == "audit":
        from .run import recipe as R
        from .taxa.library import load

        rec = R.load(args.recipe)
        rep = R.check(rec, load(rec.get("taxa", "british15")))
        print(json.dumps(rep, indent=1))
        n = sum(len(v) for v in rep["priors"].values())
        print(f"{len(rep['errors'])} errors; {n} (taxon, trait) pairs rest on a prior")


if __name__ == "__main__":
    main()
