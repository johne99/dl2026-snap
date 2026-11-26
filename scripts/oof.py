"""The pooled out-of-fold RMSE of one experiment: lab 5, TASK 2, solved.

    python scripts/oof.py models/my_try

Reads the four validation files a fold run writes (*_fold<k>_*_val.csv), keeps
the eval_ok photographs, and prints the RMSE of each fold and of the four
pooled together. The pooled number is the one that goes into EXPERIMENTS.md.
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Pooled out-of-fold RMSE of one experiment")
    ap.add_argument("folder", help="the --out folder of the four fold runs")
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.folder}/*_fold[0-9]_*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{len(files)} validation files in {a.folder}, expected 4: "
                         f"one experiment (one seed) per folder")
    d = pd.concat([pd.read_csv(f).assign(file=f) for f in files])
    d = d[d["eval_ok"] == 1]
    sq = (d["pred"] - d["usability"]) ** 2
    for f, e in sq.groupby(d["file"]):
        print(f"{f}: RMSE {np.sqrt(e.mean()):.4f} on {len(e)} photographs")
    print(f"out-of-fold RMSE {np.sqrt(sq.mean()):.4f} on {len(d)} photographs")


if __name__ == "__main__":
    main()