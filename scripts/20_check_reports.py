"""Check that numbers quoted in the documents match the files they came from.

Documents are written by hand from console output, so they drift: a rerun
changes a value and the prose keeps the old one. This re-derives every headline
figure from the saved results and compares.

Table rows are looked up by their label, ignoring case and bold markers, so
rewording the prose around a table does not break the check. A label that cannot
be found is a failure, not a skip.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcri.config import (EVAL_END_YEAR, MERGIR_START_YEAR,  # noqa: E402
                         PROCESSED_DIR, REPORTS_DIR)
from tcri.evaluate import summary  # noqa: E402
from tcri.ibtracs import label_episodes  # noqa: E402

README, PROPOSAL = ROOT / "README.md", ROOT / "grant_proposal.md"
STRUCTURE = REPORTS_DIR / "structure_report.md"
EXP_A = REPORTS_DIR / "experiment_a_report.md"
BASELINE = REPORTS_DIR / "baseline_report.md"
NUM = r"[+\-−]?\d[\d,]*(?:\.\d+)?"

fails = []
n_checked = 0


def to_float(s: str) -> float:
    return float(s.replace(",", "").replace("−", "-"))


def norm(s: str) -> str:
    return " ".join(s.replace("*", "").split()).lower()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check(path, label, quoted, actual):
    """Compare at the precision the document quotes."""
    global n_checked
    n_checked += 1
    where = f"{path.name}: {label}"
    if quoted is None:
        fails.append(f"{where}: not found")
        print(f"[ FAIL ] {where}  not found")
        return
    decimals = len(quoted.split(".")[1]) if "." in quoted else 0
    ok = abs(to_float(quoted) - actual) <= 0.5 * 10 ** -decimals + 1e-9
    print(f"[{'  ok  ' if ok else ' FAIL '}] {where}  "
          f"quoted {quoted}  actual {actual:.4f}")
    if not ok:
        fails.append(f"{where}: quoted {quoted}, actual {actual:.4f}")


def row(path, label, n_cols=None):
    """Cells of the first table row with this label (and column count)."""
    for line in read(path).splitlines():
        if not line.startswith("|"):
            continue
        cells = [norm(c) for c in line.strip().strip("|").split("|")]
        if cells[0] == norm(label) and n_cols in (None, len(cells)):
            return cells
    return None


def check_cell(path, label, col, actual, n_cols=None, part=0):
    """`part` picks one number out of a cell such as an interval."""
    cells = row(path, label, n_cols)
    nums = re.findall(NUM, cells[col]) if cells else []
    check(path, f"{label} [{col}.{part}]",
          nums[part] if len(nums) > part else None, actual)


def check_text(path, label, pattern, actual):
    """`pattern` holds one group; whitespace in it matches line breaks."""
    m = re.search(pattern.replace(" ", r"\s+"), read(path))
    check(path, label, m.group(1) if m else None, actual)


def table(name):
    return pd.read_csv(PROCESSED_DIR / name, converters={"BASIN": str},
                       parse_dates=["ISO_TIME"])


def main():
    print("document figures vs result files\n")

    # ---- model scores
    sof = table("structure_oof_recon_2000_2022.csv")
    y = sof["ri"].to_numpy(int)
    for col, label in [
            ("p_environment", "Environment"),
            ("p_environment_plus_SHIPS_IR", "Environment + SHIPS IR"),
            ("p_environment_plus_structure", "Environment + structure"),
            ("p_environment_plus_SHIPS_IR_plus_structure",
             "Environment + SHIPS IR + structure"),
            ("p_structure_only", "Structure only")]:
        s = summary(y, sof[col].to_numpy())
        for i, k in ((2, "ROC_AUC"), (3, "PR_AUC"), (4, "BSS")):
            check_cell(STRUCTURE, label, i, s[k], n_cols=5)

    fin = pd.read_csv(REPORTS_DIR / "final_comparison_recon_2000_2022.csv"
                      ).set_index("model")
    for label in ("Structure only (141 features)",
                  "CNN only (391k parameters)"):
        r = fin.loc[label[0].lower() + label[1:]
                    if label.startswith("S") else label]
        for path in (STRUCTURE, PROPOSAL):
            check_cell(path, label, 2, r["PR_AUC"], n_cols=4)

    base = pd.read_csv(REPORTS_DIR / "baseline_summary.csv").set_index("model")
    check_cell(BASELINE, "GBM, environment + IR", 3,
               base.loc["GBM env + IR", "PR_AUC"], n_cols=6)
    check_cell(PROPOSAL, "Gradient boosting, environment + IR", 2,
               base.loc["GBM env + IR", "PR_AUC"], n_cols=4)

    # ---- intervals on the gains
    g = pd.read_csv(REPORTS_DIR / "gain_intervals_recon_2000_2022.csv"
                    ).set_index(["model", "minus"])
    for label, key in [
            ("SHIPS IR over environment",
             ("environment + SHIPS IR", "environment")),
            ("Structure over environment",
             ("environment + structure", "environment")),
            ("Structure over SHIPS IR",
             ("environment + structure", "environment + SHIPS IR"))]:
        r = g.loc[key]
        check_cell(STRUCTURE, label, 1, r["dPR_AUC"], n_cols=4)
        for i, unit in ((2, "storm"), (3, "season")):
            check_cell(STRUCTURE, label, i, r[f"{unit}_lo"], 4, part=0)
            check_cell(STRUCTURE, label, i, r[f"{unit}_hi"], 4, part=1)
    st = g.loc[("environment + structure", "environment")]
    for path, pat in [
            (README, rf"over environment alone\*\* \(95% CI \[({NUM}),"),
            (PROPOSAL, rf"over environmental predictors \(95% CI \[({NUM}),")]:
        check_text(path, "structure gain, lower bound", pat, st["storm_lo"])

    # ---- sample sizes, on the stated seasons only
    lab = table("ri_labels.csv")
    lab = lab[lab["SEASON"].between(MERGIR_START_YEAR, EVAL_END_YEAR)
              & lab["overwater_24h"]].assign(sample=True)
    n_ep = label_episodes(lab)["episode_id"].nunique()
    n_pos = int(lab["ri"].sum())
    check_text(README, "episodes", rf"\*\*({NUM}) independent RI episodes", n_ep)
    check_text(README, "RI cases", rf"globally\. Not ({NUM})", n_pos)
    check_text(PROPOSAL, "episodes", rf"identifies ({NUM}) independent", n_ep)
    check_text(EXP_A, "episodes", rf"is ({NUM}) independent RI episodes", n_ep)
    check_text(EXP_A, "RI cases", rf"episodes\*\*, not ({NUM}) cases", n_pos)
    for path in (PROPOSAL, EXP_A):
        check_text(path, "labelled cases", rf"ll ({NUM}) labelled cases",
                   len(lab))
    rec_ep = label_episodes(sof.assign(sample=True))["episode_id"].nunique()
    for path in (STRUCTURE, PROPOSAL):
        check_text(path, "episodes among the 880",
                   rf"from (?:only )?({NUM}) independent episodes", rec_ep)

    # ---- experiment A: quantization
    q = pd.read_csv(REPORTS_DIR / "expA_quantization.csv").set_index("sample")
    for path, dv in ((EXP_A, "Dvorak-derived (all others)"),
                     (PROPOSAL, "Dvorak-derived (all other basins)")):
        for label, key in (("Recon-verified (NA/EP)", "recon-verified (NA/EP)"),
                           (dv, "Dvorak-derived (others)"),
                           ("Difference", "difference")):
            r = q.loc[key]
            if key != "difference":
                check_cell(path, label, 1, r["n"], 4)
            check_cell(path, label, 2, r["contrast"], 4)
            check_cell(path, label, 3, r["ci_lo"], 4, part=0)
            check_cell(path, label, 3, r["ci_hi"], 4, part=1)
    qb = pd.read_csv(REPORTS_DIR / "expA_quantization_by_basin.csv",
                     keep_default_na=False).set_index("basin")
    for b, r in qb.iterrows():
        for path, off, n in ((EXP_A, 1, 5), (PROPOSAL, 0, 4)):
            check_cell(path, b, 1 + off, r["contrast"], n)
            check_cell(path, b, 2 + off, r["ci_lo"], n, part=0)
            check_cell(path, b, 2 + off, r["ci_hi"], n, part=1)

    # ---- experiment A: recoverability and transfer
    ir = pd.read_csv(REPORTS_DIR / "expA_ir_to_intensity.csv").set_index("sample")
    for k, r in ir.iterrows():
        check_cell(EXP_A, k, 1, r["n"], 5)
        check_cell(EXP_A, k, 3, r["R2"], 5)
    tr = pd.read_csv(REPORTS_DIR / "expA_transfer.csv").set_index("model")
    for k, r in tr.iterrows():
        label = k.replace("environment + IR", "env + IR").replace("->", "→")
        check_cell(EXP_A, label, 1, r["n"], 7)
        check_cell(EXP_A, label, 3, r["ROC_AUC"], 7)

    asym = pd.read_csv(REPORTS_DIR / "expA_transfer_asymmetry.csv"
                       ).set_index("features")

    def auc(f, a, b):
        return tr.loc[f"{f}: {a} -> {b}", "ROC_AUC"]

    for f, label in (("environment", "environment"),
                     ("environment + IR", r"env \+ IR")):
        point = ((auc(f, "recon", "recon") - auc(f, "Dvorak", "recon"))
                 - (auc(f, "Dvorak", "Dvorak") - auc(f, "recon", "Dvorak")))
        pre = rf"\| {label} \| Dvorak \| {NUM} \| {NUM} \| {NUM} \| "
        check_text(EXP_A, f"{f} asymmetry", pre + rf"\*\*({NUM})", point)
        check_text(EXP_A, f"{f} asymmetry, lower bound",
                   pre + rf"\*\*{NUM}\*\* \| \[({NUM}),", asym.loc[f, "ci_lo"])
        if f == "environment":
            check_text(README, "asymmetry", rf"asymmetry ({NUM}) ROC", point)
            check_text(PROPOSAL, "asymmetry",
                       rf"asymmetry is ({NUM}) for", point)

    print()
    if fails:
        print(f"{len(fails)} of {n_checked} mismatch:")
        for f in fails:
            print("  " + f)
        return 1
    print(f"all {n_checked} quoted figures match their source files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
