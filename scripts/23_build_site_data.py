"""Export the data behind the storm explorer in docs/.

The page is static: each storm becomes one JavaScript file holding its track,
the out-of-fold RI probabilities and its infrared frames. Data are assigned to
`window.TCRI` rather than fetched as JSON so that docs/index.html also works
when opened straight from disk, where browsers refuse fetch().

Frames are one tall greyscale PNG per storm, 128 px wide, one frame under
another. Pixel value 0 is missing; otherwise temperature is linear in the pixel
value, so the page can colour the image itself and read temperatures back.

    python scripts/23_build_site_data.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcri.config import PROCESSED_DIR, RI_WINDOW_H  # noqa: E402
from tcri.evaluate import contingency  # noqa: E402
from tcri.ibtracs import load_raw, to_synoptic  # noqa: E402

TAG = "recon_2000_2022"
MODEL = "p_environment_plus_structure"
OUT = ROOT / "docs" / "data"
MAX_NAN_FRAC = 0.05

# Pixel value 1..255 -> degrees Celsius.
BT_MIN_C, BT_STEP_C = -95.0, 0.5

# Chosen to show the model succeeding, failing and crying wolf, not to flatter
# it. Keys are the page's URL fragments.
STORMS = {
    "willa-2018": "2018292N14261",
    "rita-2005": "2005261N21290",
    "maria-2017": "2017260N12310",
    "harvey-2017": "2017228N14314",
    "felix-2007": "2007244N12303",
    "wilma-2005": "2005289N18282",
    "katrina-2005": "2005236N23285",
    "irma-2017": "2017242N16333",
    "epsilon-2020": "2020291N32305",
    "erick-2013": "2013186N13262",
}
PROB_BINS = [0.0, 0.05, 0.15, 0.30, 0.50, 1.0]


def table(path):
    return pd.read_csv(path, converters={"BASIN": str},
                       parse_dates=["ISO_TIME"])


def encode_frame(kelvin: np.ndarray) -> np.ndarray:
    c = kelvin.astype(np.float32) - 273.15
    code = np.clip(np.round((c - BT_MIN_C) / BT_STEP_C) + 1, 1, 255)
    return np.where(np.isfinite(c), code, 0).astype(np.uint8)


def png_data_uri(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def num(v, digits=1):
    """JSON has no NaN."""
    return None if pd.isna(v) else round(float(v), digits)


def percentile_of(reference: np.ndarray, v: float):
    if pd.isna(v):
        return None
    return int(round(100 * np.searchsorted(reference, v) / len(reference)))


def write_js(path: Path, target: str, obj) -> None:
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    path.write_text("window.TCRI=window.TCRI||{storms:{}};"
                    f"window.TCRI.{target}={body};\n",
                    encoding="utf-8", newline="\n")


def overall(oof: pd.DataFrame) -> dict:
    y, p = oof["ri"].to_numpy(int), oof[MODEL].to_numpy()
    thresholds = {}
    for t in range(5, 65, 5):
        c = contingency(y, p, t / 100)
        thresholds[t] = {k: c[k] for k in ("hits", "misses", "false_alarms")}
    which = np.digitize(p, PROB_BINS[1:-1])
    bins = [{"lo": PROB_BINS[i], "hi": PROB_BINS[i + 1],
             "n": int((which == i).sum()),
             "observed": round(float(y[which == i].mean()), 4)}
            for i in range(len(PROB_BINS) - 1)]
    return {"cases": len(y), "positives": int(y.sum()),
            "storms": int(oof["SID"].nunique()),
            "seasons": [int(oof["SEASON"].min()), int(oof["SEASON"].max())],
            "thresholds": thresholds, "bins": bins}


def main():
    oof = table(PROCESSED_DIR / f"final_oof_{TAG}.csv")
    idx = table(PROCESSED_DIR / "patches" / f"index_{TAG}.csv")
    patches = np.load(PROCESSED_DIR / "patches" / f"patches_{TAG}.npy",
                      mmap_mode="r")
    st = table(PROCESSED_DIR / f"structure_{TAG}.csv")
    ships = pd.read_csv(PROCESSED_DIR / "ri_with_ships.csv",
                        parse_dates=["ISO_TIME"],
                        usecols=["SID", "ISO_TIME", "shrd"])
    dav_ref = np.sort(st["dav_350"].dropna().to_numpy())
    track = to_synoptic(load_raw())

    OUT.mkdir(parents=True, exist_ok=True)
    key = ["SID", "ISO_TIME"]
    cases = (idx.merge(oof[key + [MODEL]], on=key, how="left")
             .merge(st[key + ["dav_350", "cold0_200_lt50", "eye_contrast"]],
                    on=key, how="left")
             .merge(ships.drop_duplicates(key), on=key, how="left"))

    listing = []
    for slug, sid in STORMS.items():
        c = cases[cases["SID"] == sid].set_index("ISO_TIME").sort_index()
        if c.empty:
            raise SystemExit(f"{slug}: no cases for {sid}")
        end = c.index[-1] + pd.Timedelta(hours=RI_WINDOW_H)
        tr = track[(track["SID"] == sid) & track["ISO_TIME"].between(
            c.index[0], end) & track["USA_WIND"].notna()]

        frames, steps = [], []
        for r in tr.itertuples():
            s = {"t": f"{r.ISO_TIME:%Y-%m-%dT%H:%MZ}", "v": int(r.USA_WIND),
                 "lat": num(r.LAT), "lon": num(r.LON), "img": None, "p": None}
            if r.ISO_TIME in c.index:
                k = c.loc[r.ISO_TIME]
                bt = np.asarray(patches[int(k["row"]), -1])
                if np.isnan(bt).mean() <= MAX_NAN_FRAC:
                    s["img"] = len(frames)
                    frames.append(encode_frame(bt))
                s |= {"p": num(k[MODEL], 4), "ri": int(k["ri"]),
                      "dv": int(k["dv24"]), "shear": num(k["shrd"]),
                      "cold": num(k["cold0_200_lt50"], 0),
                      "eye": num(k["eye_contrast"])}
                # DAV is low for symmetric storms; flip it so high = symmetric.
                pct = percentile_of(dav_ref, k["dav_350"])
                s["sym"] = None if pct is None else 100 - pct
            steps.append(s)

        info = {"slug": slug, "name": c["NAME"].iloc[0].title(),
                "season": int(c["SEASON"].iloc[0]),
                "basin": c["BASIN"].iloc[0],
                "vmax": int(tr["USA_WIND"].max()),
                "forecasts": sum(s["p"] is not None for s in steps)}
        p = OUT / f"{slug}.js"
        write_js(p, f"storms[{json.dumps(slug)}]",
                 info | {"steps": steps, "frames": len(frames),
                         "sprite": png_data_uri(np.vstack(frames))})
        listing.append(info)
        print(f"  {slug:<14} {len(steps):>3} steps  {len(frames):>3} frames  "
              f"{p.stat().st_size/1e3:7.0f} kB")

    write_js(OUT / "index.js", "index",
             {"storms": listing, "overall": overall(oof),
              "bt": {"min": BT_MIN_C, "step": BT_STEP_C},
              "patch": {"px": patches.shape[-1], "km": 8}})
    total = sum(f.stat().st_size for f in OUT.glob("*.js"))
    print(f"wrote {len(listing)} storms to {OUT}  ({total/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
