"""The storm explorer's hand-written copy must agree with its exported data."""
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
ALERT = 0.15                    # the page's default alert line


def payload(name):
    text = (DOCS / "data" / f"{name}.js").read_text(encoding="utf-8")
    text = text.split("{storms:{}};", 1)[1]
    return json.loads(text.split("=", 1)[1].rstrip().rstrip(";"))


def copy_labels():
    """{slug: [zh label, en label]} from text.js."""
    text = (DOCS / "text.js").read_text(encoding="utf-8")
    out = {}
    for slug, label in re.findall(
            r'"([a-z]+-\d{4})": \["[^"]*", "([^"]*)"', text):
        out.setdefault(slug, []).append(label)
    return out


def test_every_storm_has_copy_in_both_languages():
    slugs = [s["slug"] for s in payload("index")["storms"]]
    labels = copy_labels()
    assert sorted(labels) == sorted(slugs)
    assert all(len(v) == 2 for v in labels.values())


def test_labels_match_the_scores():
    for slug, (zh, en) in copy_labels().items():
        scored = [s for s in payload(slug)["steps"] if s["p"] is not None]
        ri = [s for s in scored if s["ri"]]
        hits = sum(s["p"] >= ALERT for s in ri)
        false = sum(s["p"] >= ALERT for s in scored if not s["ri"])
        if ri:
            want = f"抓到 {hits}／{len(ri)}", f"Caught {hits} of {len(ri)}"
        else:
            want = f"誤報 {false} 次", f"{false} false alarms"
        assert (zh, en) == want, slug


def test_frames_and_outcomes_are_consistent():
    for s in payload("index")["storms"]:
        d = payload(s["slug"])
        used = [x["img"] for x in d["steps"] if x["img"] is not None]
        assert used == list(range(d["frames"]))
        for x in d["steps"]:
            if x["p"] is not None:
                assert 0 <= x["p"] <= 1 and x["ri"] == (x["dv"] >= 30)
