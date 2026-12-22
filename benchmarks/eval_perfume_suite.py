#!/usr/bin/env python3
"""
Evaluates the 48-formula dev / held_out perfume trajectory suite against the live API.
Usage:
  python benchmarks/eval_perfume_suite.py --split dev
  python benchmarks/eval_perfume_suite.py --split held_out
  python benchmarks/eval_perfume_suite.py --split all
"""
import argparse
import json
import urllib.request
from pathlib import Path


def match_phase(smell_name: str, tags: list, expected_keywords: list) -> bool:
    haystack = (smell_name + " " + " ".join(tags)).lower()
    # Strictly require the headline smell_name to contain at least one expected keyword
    # (or "faded" if expected is faded)
    s_low = smell_name.lower()
    for kw in expected_keywords:
        if kw in s_low:
            return True
        if kw == "vanilla" and ("gourmand" in s_low or "sweet" in s_low):
            return True
        if kw == "amber" and "balsamic" in s_low:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "held_out", "all"], default="dev")
    ap.add_argument("--url", default="http://127.0.0.1:8080/api/trajectory")
    args = ap.parse_args()

    suite_path = Path(__file__).resolve().parent / "perfume_trajectory_suite.json"
    suite = json.loads(suite_path.read_text())
    if args.split != "all":
        suite = [x for x in suite if x["split"] == args.split]

    full_pass = 0
    phase_hits = {"top": 0, "heart": 0, "base": 0}
    total = len(suite)

    for item in suite:
        formula = [{"name": x["name"], "smiles": x["smiles"], "ratio": x["quantity_pct"]} for x in item["formula"]]
        req = urllib.request.Request(
            args.url,
            data=json.dumps({"formula": formula, "calibration_mode": "multi_source"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            d = json.loads(resp.read().decode())
        snaps = {s["time_hours"]: s for s in d["snapshots"]}

        s_top = snaps[0.0]
        s_heart = snaps[4.0]
        s_base = snaps[24.0]

        ok_top = match_phase(s_top["dominant_single_scent"]["smell_name"], [t["tag_name"] for t in s_top["active_tags"]], item["expected"]["top"])
        ok_heart = match_phase(s_heart["dominant_single_scent"]["smell_name"], [t["tag_name"] for t in s_heart["active_tags"]], item["expected"]["heart"])
        ok_base = match_phase(s_base["dominant_single_scent"]["smell_name"], [t["tag_name"] for t in s_base["active_tags"]], item["expected"]["base"])

        phase_hits["top"] += int(ok_top)
        phase_hits["heart"] += int(ok_heart)
        phase_hits["base"] += int(ok_base)
        passed = ok_top and ok_heart and ok_base
        full_pass += int(passed)

        mark = "PASS" if passed else "FAIL"
        print(
            f"[{mark}] {item['id']} ({item['title']:32s}) | "
            f"0h={s_top['dominant_single_scent']['smell_name']:18s}({'✓' if ok_top else '✗'}) | "
            f"4h={s_heart['dominant_single_scent']['smell_name']:18s}({'✓' if ok_heart else '✗'}) | "
            f"24h={s_base['dominant_single_scent']['smell_name']:18s}({'✓' if ok_base else '✗'})"
        )

    print("-" * 100)
    print(
        f"Split={args.split} | Full 3-Phase Pass: {full_pass}/{total} ({100.0*full_pass/max(1,total):.1f}%) | "
        f"Top={phase_hits['top']}/{total}, Heart={phase_hits['heart']}/{total}, Base={phase_hits['base']}/{total}"
    )


if __name__ == "__main__":
    main()
