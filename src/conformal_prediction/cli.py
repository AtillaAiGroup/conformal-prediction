"""CLI: python -m conformal_prediction benchmark|demo [--alpha 0.1]"""
from __future__ import annotations
import argparse, json
from .benchmark import run_benchmark, format_table

def main(argv=None):
    p = argparse.ArgumentParser(prog="conformal-prediction")
    p.add_argument("command", choices=["benchmark", "demo"])
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    rows = run_benchmark(a.alpha, a.seed)
    if a.json:
        print(json.dumps({k: {"coverage": v[0], "width": v[1]} for k, v in rows.items()}, indent=2))
    else:
        print(f"Target coverage: {1-a.alpha:.0%}  (synthetic data, seed={a.seed})")
        print(format_table(rows))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
