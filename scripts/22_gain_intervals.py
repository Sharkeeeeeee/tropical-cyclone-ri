"""How certain are the differences between models?

Every comparison in the reports is a difference between two sets of out-of-fold
predictions on the same cases. This puts a 95% interval on each one with a
paired bootstrap: resample whole storms (or whole seasons), rescore both models
on the same resample, and take the difference. Cases inside a storm are strongly
autocorrelated, so resampling them individually would understate the noise.

The models are not refitted, so the intervals cover sampling of the test cases
and not training-set or seed variance. They are, if anything, too narrow.

    python -u scripts/22_gain_intervals.py --tag recon_2000_2022
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcri.config import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

PAIRS = [
    ("environment + SHIPS IR", "environment"),
    ("environment + structure", "environment"),
    ("environment + structure", "environment + SHIPS IR"),
    ("environment + CNN probability", "environment"),
    ("environment + CNN embedding", "environment"),
    ("environment + structure + CNN", "environment + structure"),
    ("structure only", "CNN only"),
]


def column(model: str) -> str:
    if model == "CNN only":
        return "p_cnn_only"
    return "p_" + model.replace(" ", "_").replace("+", "plus")


def paired_bootstrap(d, unit, n_boot, seed):
    """n_boot x len(PAIRS) array of PR AUC differences."""
    rng = np.random.default_rng(seed)
    y = d["ri"].to_numpy(int)
    names = sorted({m for p in PAIRS for m in p})
    preds = {m: d[column(m)].to_numpy() for m in names}
    blocks = list(d.groupby(unit).indices.values())
    out = np.empty((n_boot, len(PAIRS)))
    for b in range(n_boot):
        i = np.concatenate([blocks[k] for k in
                            rng.integers(0, len(blocks), len(blocks))])
        s = {m: average_precision_score(y[i], preds[m][i]) for m in names}
        out[b] = [s[a] - s[c] for a, c in PAIRS]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="recon_2000_2022")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = pd.read_csv(PROCESSED_DIR / f"final_oof_{a.tag}.csv",
                    converters={"BASIN": str})
    y = d["ri"].to_numpy(int)
    print(f"{len(d):,} cases, {y.sum():,} RI, {d['SID'].nunique():,} storms, "
          f"{d['SEASON'].nunique()} seasons, {a.boot} resamples")

    rows = [{"model": m, "minus": c,
             "dPR_AUC": average_precision_score(y, d[column(m)])
             - average_precision_score(y, d[column(c)])} for m, c in PAIRS]
    for unit, name in (("SID", "storm"), ("SEASON", "season")):
        lo, hi = np.percentile(paired_bootstrap(d, unit, a.boot, a.seed),
                               [2.5, 97.5], axis=0)
        for r, l, h in zip(rows, lo, hi):
            r[f"{name}_lo"], r[f"{name}_hi"] = l, h
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    out = REPORTS_DIR / f"gain_intervals_{a.tag}.csv"
    res.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
