#!/usr/bin/env python3
"""
Step 3: Large-Scale Stress Test & Human Accord Recognition Benchmark
across all >=90% SMILES-resolved Olfactorian formulas on Skin (32C) & Blotter (22C).

Strict Non-Circular Ground Truth:
  - Does NOT use Olfactorian's auto-computed `odor_profile` or `pyramid_profile`.
  - Extracts human-authored olfactory target families strictly from the perfumer's
    formula title + human summary + tags (specifically on named Accords and clear
    single/dual-family compositions).
  - Stress-tests the full production UI pipeline (dynamic grid -> Stage 1/2/3 ->
    consolidate_scent_zones -> extract_dynamic_phases) on both Skin (32C) and
    Blotter (22C), flagging concrete edge-case failure modes.

Outputs:
  - olfactory_data_extracted/olfactorian_benchmark_results.json
  - olfactory_data_extracted/olfactorian_benchmark_report.md
"""

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in [ROOT, ROOT / "v3_stage1", ROOT / "v3_stage2", ROOT / "v3_stage3"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage3.models.user_semantic_engine import UserSemanticEngine
from full_benchmarking.eval_bench1_and_bench3 import init_western_perfumer

DATA_DIR = ROOT / "olfactory_data_extracted"
IN_CHEM = DATA_DIR / "resolved_chemicals_master.csv"
IN_FORM = DATA_DIR / "resolved_formulas_summary.csv"
IN_ING = DATA_DIR / "formula_ingredients.csv"
OUT_JSON = DATA_DIR / "olfactorian_benchmark_results.json"
OUT_MD = DATA_DIR / "olfactorian_benchmark_report.md"

# Explicit human-title keyword -> AuraSense coarse family mapping (STRICTLY from formula name/title)
TITLE_FAMILY_RULES: List[Tuple[re.Pattern, Set[str]]] = [
    (re.compile(r"\b(citrus|bergamot|lemon|lime|orange|mandarin|grapefruit|yuzu|neroli|petitgrain|tangerine|aperol|pomelo|verbena)\b", re.I), {"Citrus Top Note"}),
    (re.compile(r"\b(rose|rosy|damask|centifolia|peony|geranium)\b", re.I), {"Rose / Rosy Note", "Floral Heart Note"}),
    (re.compile(r"\b(floral|jasmine|muguet|lily|lilac|violet|iris|orris|osmanthus|tuberose|gardenia|magnolia|mimosa|hyacinth|narcissus|freesia|honeysuckle|ylang|blossom|flower|lavender|heliotrope|lotus|carnation|frangipani|plumeria|tiare)\b", re.I), {"Floral Heart Note"}),
    (re.compile(r"\b(fruit|fruity|banana|peach|pear|apple|strawberry|raspberry|cherry|berry|berries|mango|pineapple|plum|apricot|melon|watermelon|blackcurrant|cassis|fig|grape|passionfruit|lychee|guava|coconut|pomegranate|rhubarb|quince|kiwi)\b", re.I), {"Fruity Fresh Note"}),
    (re.compile(r"\b(green|leaf|leaves|grass|herbal|herb|mint|basil|tea|matcha|galbanum|violet leaf|bamboo|ivy|tomato leaf|sage|rosemary|thyme|cypress|pine|fir|eucalyptus|camphor|forest|moss|oakmoss|fern|fougere)\b", re.I), {"Green / Herbal Note"}),
    (re.compile(r"\b(wood|woody|sandalwood|cedar|cedarwood|vetiver|oud|agarwood|guaiac|hinoki|iso e|cypress|cashmere wood|driftwood|teak|mahogany|birch|pine)\b", re.I), {"Woody Base Note"}),
    (re.compile(r"\b(patchouli|earthy|earth|soil|petrichor|geosmin|mushroom|moss|oakmoss|root|orris|vetiver)\b", re.I), {"Earthy / Patchouli Note", "Woody Base Note"}),
    (re.compile(r"\b(amber|ambergris|balsam|balsamic|benzoin|labdanum|frankincense|olibanum|myrrh|incense|resin|resinous|opoponax|elemi|styrax|oriental)\b", re.I), {"Balsamic / Amber Note"}),
    (re.compile(r"\b(vanilla|vanillin|gourmand|caramel|chocolate|cocoa|coffee|honey|sugar|candy|marshmallow|cream|creamy|milk|milky|lactonic|butter|cake|bread|cookie|praline|toffee|maple|rum|whiskey|boozy|sweet|bakery|pastry|almond)\b", re.I), {"Gourmand / Sweet Note"}),
    (re.compile(r"\b(tonka|coumarin|hay|tobacco)\b", re.I), {"Tonka / Coumarin Note", "Gourmand / Sweet Note", "Balsamic / Amber Note"}),
    (re.compile(r"\b(musk|musky|animalic|civet|castoreum|skin|clean|white musk|ambrette|cashmeran)\b", re.I), {"Musky / Animalic Note"}),
    (re.compile(r"\b(spice|spicy|cinnamon|clove|pepper|cardamom|ginger|nutmeg|saffron|anise|coriander|cumin|chai|incense)\b", re.I), {"Spicy Warm Note"}),
    (re.compile(r"\b(leather|suede|smoke|smoky|tar|birch tar|oud|tobacco|burnt)\b", re.I), {"Leather / Smoky Note"}),
    (re.compile(r"\b(marine|aquatic|ocean|sea|water|ozonic|ozone|rain|salt|salty|calone|coastal|breeze)\b", re.I), {"Marine / Aquatic Note"}),
    (re.compile(r"\b(aldehyd|sparkling|champagne|soapy|clean linen)\b", re.I), {"Aldehydic / Sparkling Note"}),
    (re.compile(r"\b(nut|nutty|hazelnut|pistachio|walnut|peanut|roasted|sesame|popcorn|pyrazine|coffee)\b", re.I), {"Nutty / Pyrazine Note", "Gourmand / Sweet Note"}),
]


def extract_title_targets(name: str) -> Set[str]:
    targets: Set[str] = set()
    for pat, fams in TITLE_FAMILY_RULES:
        if pat.search(str(name or "")):
            targets |= fams
    return targets


def eval_single_substrate(
    eng: UserSemanticEngine,
    user: Any,
    ft: List[Tuple[str, float, str]],
    substrate: str,
    temp_c: float,
) -> Dict[str, Any]:
    tp, axis_max = eng.compute_dynamic_time_grid(formula=ft, substrate=substrate, temp_celsius=temp_c)
    raw_traj = eng.encode_formula_trajectory(formula=ft, time_points_hours=tp, substrate=substrate, temp_celsius=temp_c)

    snaps = []
    prev_tag, env = None, None
    max_oav_seen = 0.0
    max_oav_mol = ""
    all_active_tags: Set[str] = set()
    raw_winners = []

    for t_hr in sorted(tp):
        snap = raw_traj[t_hr]
        avg_ox = sum(snap["autoxidation_levels"].values()) / max(1, len(snap["autoxidation_levels"]))
        sc = eng.predict_single_scent_at_t(
            snap=snap,
            user=user,
            prev_tag_name=prev_tag,
            max_intensity_envelope=env,
            autoxidation_pct=round(avg_ox * 100.0, 2),
            include_specialists=True,
        )
        prev_tag = sc.pop("_raw_tag", None)
        env = sc["intensity_pct"]
        oav_eff = float(sc.get("oav_eff", 0.0))
        if oav_eff > max_oav_seen:
            max_oav_seen = oav_eff
            if sc.get("driver_molecules"):
                max_oav_mol = sc["driver_molecules"][0]

        tag_preds = user.predict_tags(
            snap["z_manifold_norm"],
            alpha=0.10,
            physical_states=snap.get("component_physical_states"),
            autoxidation_pct=round(avg_ox * 100.0, 2),
            v4_comp_sem=snap.get("v4_component_semantics"),
            occupancy_weights=snap.get("occupancy_weights"),
        )
        for t in tag_preds["active_tags"]:
            all_active_tags.add(t["tag_name"])

        raw_winners.append((round(float(t_hr), 2), sc["smell_name"], int(round(sc["intensity_pct"]))))
        snaps.append({
            "time_hours": float(t_hr),
            "dominant_single_scent": sc,
            "occupancy_weights": snap["occupancy_weights"],
        })

    # Check trace-ingredient hijack (a <1% weight ingredient holding >70% occupancy at t>=2h)
    weight_map = {n: frac for n, frac, _ in ft}
    hijack_mol = ""
    for s in snaps:
        if s["time_hours"] >= 2.0 and s["dominant_single_scent"]["intensity_pct"] > 5.0:
            for m, occ in (s["occupancy_weights"] or {}).items():
                if float(occ) >= 0.70 and weight_map.get(m, 1.0) < 0.01:
                    hijack_mol = f"{m} ({weight_map[m]*100:.2f}% wt -> {occ*100:.0f}% occ @ {s['time_hours']:.1f}h)"
                    break
        if hijack_mol:
            break

    eng.consolidate_scent_zones(snaps, max_active_zones=3)
    phases = eng.extract_dynamic_phases(snaps)

    active_phases = [p for p in phases if not p.get("is_faded")]
    faded_phases = [p for p in phases if p.get("is_faded")]
    phase_coarse: Set[str] = set()
    for p in active_phases:
        phase_coarse.update(p.get("coarse_parents") or [])

    t_fade = float(faded_phases[0]["t_start"]) if faded_phases else float(tp[-1])
    inten_0 = float(snaps[0]["dominant_single_scent"]["intensity_pct"])
    inten_end = float(snaps[-1]["dominant_single_scent"]["intensity_pct"])
    has_point_tail = any(abs(float(p["t_end"]) - float(p["t_start"])) < 1e-4 for p in active_phases)

    return {
        "n_active_phases": len(active_phases),
        "has_faded": bool(faded_phases),
        "t_fade_h": round(t_fade, 2),
        "axis_max_h": float(axis_max),
        "inten_0_pct": round(inten_0, 1),
        "inten_end_pct": round(inten_end, 1),
        "max_oav_eff": round(max_oav_seen, 2),
        "max_oav_mol": max_oav_mol,
        "trace_hijack": hijack_mol,
        "has_point_tail": has_point_tail,
        "phase_coarse": sorted(phase_coarse),
        "broad_active_tags": sorted(all_active_tags),
        "phases": [
            {
                "role": p["role"],
                "time_label": p["time_label"],
                "smell_name": p["smell_name"],
                "strength": p["qualitative_strength"],
                "inten_range": p.get("intensity_range_label", f"{p['intensity_pct']}%"),
                "drivers": p.get("driver_molecules", []),
            }
            for p in phases
        ],
    }


def main():
    t0 = time.time()
    df_chem = pd.read_csv(IN_CHEM)
    df_form = pd.read_csv(IN_FORM)
    df_ing = pd.read_csv(IN_ING)

    CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")
    def _norm(s: str) -> str:
        s = str(s or "").strip().lower()
        s = re.sub(r"\s*\([^)]*%[^)]*\)", "", s)
        s = re.sub(r"\s+\d+(?:\.\d+)?%.*$", "", s)
        return re.sub(r"[^a-z0-9]+", " ", s).strip()

    def _gkey(row) -> str:
        cas = str(row["main_material_cas"]).strip() if pd.notna(row["main_material_cas"]) else ""
        if CAS_RE.match(cas):
            return f"CAS:{cas}"
        mid = str(row["main_material_id"]).strip() if pd.notna(row["main_material_id"]) else ""
        if mid:
            return f"MID:{mid}"
        return f"NAME:{_norm(row['material_name'])}"

    df_ing["chem_key"] = df_ing.apply(_gkey, axis=1)
    key_to_smi = dict(zip(df_chem["chem_key"], df_chem["smiles"].fillna("")))
    key_to_name = dict(zip(df_chem["chem_key"], df_chem["main_material_name"].fillna(df_chem["common_name"].fillna(""))))
    key_to_cls = dict(zip(df_chem["chem_key"], df_chem["material_class"].fillna("")))

    # Select all formulas with >=90% resolved SMILES active mass and >=3 resolved chemicals
    elig = df_form[(df_form["smiles_mass_coverage"] >= 0.90) & (df_form["n_resolved_smiles"] >= 3)].copy()
    print(f"Selected {len(elig)} formulas (>=90% SMILES coverage, >=3 resolved ingredients)...")
    print(f"  100% resolved subset: {int((elig['smiles_mass_coverage'] >= 0.999).sum())}")
    print(f"  Named Accords subset: {int(elig['is_accord'].sum())}")

    eng = UserSemanticEngine(device="cpu", use_empirical_refs=True)
    user = init_western_perfumer(eng)

    ing_by_slug = {slug: grp for slug, grp in df_ing.groupby("formula_slug")}
    results = []
    errors = []

    for i, row in enumerate(elig.itertuples(index=False), 1):
        slug = row.slug
        grp = ing_by_slug[slug]
        # Build normalized formula_tuples (name, weight_frac, smiles), merging duplicate SMILES
        smi_agg: Dict[str, Tuple[str, float]] = {}
        for ir in grp.itertuples(index=False):
            if bool(ir.is_solvent) if pd.notna(ir.is_solvent) else False:
                continue
            ck = ir.chem_key
            if key_to_cls.get(ck) == "solvent":
                continue
            smi = str(key_to_smi.get(ck, "")).strip()
            if not smi:
                continue
            w = float(ir.active_amount_g) if pd.notna(ir.active_amount_g) and float(ir.active_amount_g) > 0 else (float(ir.amount_g) if pd.notna(ir.amount_g) else 0.0)
            if w <= 0:
                continue
            nm = str(key_to_name.get(ck) or ir.material_name or smi[:12]).strip()
            if smi in smi_agg:
                smi_agg[smi] = (smi_agg[smi][0], smi_agg[smi][1] + w)
            else:
                smi_agg[smi] = (nm, w)

        if len(smi_agg) < 2:
            continue
        tot_w = sum(w for _, w in smi_agg.values())
        # Ensure unique names for Stage 1 dict keys
        used_names: Dict[str, int] = {}
        ft = []
        for smi, (nm, w) in smi_agg.items():
            if nm in used_names:
                used_names[nm] += 1
                nm_u = f"{nm}_{used_names[nm]}"
            else:
                used_names[nm] = 1
                nm_u = nm
            ft.append((nm_u, w / tot_w, smi))

        title_targets = extract_title_targets(row.name)
        try:
            skin_res = eval_single_substrate(eng, user, ft, "skin", 32.0)
            blot_res = eval_single_substrate(eng, user, ft, "blotter", 22.0)

            top1_hit_skin = bool(title_targets & set(skin_res["phase_coarse"])) if title_targets else None
            broad_hit_skin = bool(title_targets & set(skin_res["broad_active_tags"])) if title_targets else None
            top1_hit_blot = bool(title_targets & set(blot_res["phase_coarse"])) if title_targets else None
            broad_hit_blot = bool(title_targets & set(blot_res["broad_active_tags"])) if title_targets else None

            results.append({
                "slug": slug,
                "name": row.name,
                "is_accord": bool(row.is_accord),
                "is_100pct": bool(row.smiles_mass_coverage >= 0.999),
                "smiles_coverage": float(row.smiles_mass_coverage),
                "n_mols": len(ft),
                "title_targets": sorted(title_targets),
                "top1_hit_skin": top1_hit_skin,
                "broad_hit_skin": broad_hit_skin,
                "top1_hit_blot": top1_hit_blot,
                "broad_hit_blot": broad_hit_blot,
                "skin": skin_res,
                "blotter": blot_res,
            })
        except Exception as e:
            errors.append({"slug": slug, "name": row.name, "error": str(e)})

        if i % 25 == 0 or i == len(elig):
            elapsed = time.time() - t0
            print(f"  Progress {i}/{len(elig)} ({elapsed:.1f}s, errors={len(errors)})")

    OUT_JSON.write_text(json.dumps({"n_tested": len(results), "n_errors": len(errors), "errors": errors, "results": results}, indent=2))

    # ===== Aggregate Metrics & Failure Modes =====
    n_tot = len(results)
    titled = [r for r in results if r["title_targets"]]
    accords_titled = [r for r in titled if r["is_accord"]]
    pure100_titled = [r for r in titled if r["is_100pct"]]

    def _rate(lst, key):
        if not lst:
            return "0/0 (0.0%)"
        h = sum(1 for r in lst if r[key])
        return f"{h}/{len(lst)} ({100*h/len(lst):.1f}%)"

    # Physics sanity: skin vs blotter differential
    skin_faster_or_lower = sum(
        1 for r in results
        if (r["skin"]["inten_end_pct"] <= r["blotter"]["inten_end_pct"] + 2.0)
        and (r["skin"]["t_fade_h"] <= r["blotter"]["t_fade_h"] + 0.5)
    )

    # Edge-case failure counts on skin 32C
    oav_explosions = [r for r in results if r["skin"]["max_oav_eff"] > 1e6]
    premature_fades = [r for r in results if r["skin"]["has_faded"] and r["skin"]["t_fade_h"] < 1.0]
    sub_thresh_all = [r for r in results if r["skin"]["n_active_phases"] == 0]
    point_tails = [r for r in results if r["skin"]["has_point_tail"]]
    hijacks = [r for r in results if r["skin"]["trace_hijack"]]
    skin_phase_dist = Counter(r["skin"]["n_active_phases"] for r in results)
    blot_phase_dist = Counter(r["blotter"]["n_active_phases"] for r in results)

    # Top hijack offenders
    hijack_mols = Counter(r["skin"]["trace_hijack"].split(" (")[0] for r in hijacks)
    oav_mol_counts = Counter(r["skin"]["max_oav_mol"] for r in oav_explosions)

    # Title misses (for debugging)
    misses = [r for r in accords_titled if not r["top1_hit_skin"]]

    lines = [
        "# Olfactorian Real-World Stress Test & Human Accord Benchmark Report",
        "",
        f"- **Formulas Tested (`>=90%` pure-chemical SMILES coverage):** **{n_tot}** (100% pure-chemical subset: **{sum(1 for r in results if r['is_100pct'])}**; runtime errors: **{len(errors)}**)",
        f"- **Runtime:** {time.time() - t0:.1f}s (both `skin 32 °C` and `blotter 22 °C` full UI pipeline)",
        f"- **Raw Results JSON:** [olfactorian_benchmark_results.json](file://{OUT_JSON})",
        "",
        "---",
        "",
        "## 1. Non-Circular Human-Title Accord Recognition (Title Ground Truth Only)",
        "*(Evaluated strictly against olfactory families explicitly named by the human perfumer in the formula title — never using Olfactorian's auto-computed `odor_profile`.)*",
        "",
        "| Subset | N | Skin `32°C` Top-1 Phase Hit | Skin `32°C` Broad Conformal Hit | Blotter `22°C` Top-1 Phase Hit | Blotter `22°C` Broad Conformal Hit |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **All Titled Formulas** | {len(titled)} | **{_rate(titled, 'top1_hit_skin')}** | **{_rate(titled, 'broad_hit_skin')}** | {_rate(titled, 'top1_hit_blot')} | {_rate(titled, 'broad_hit_blot')} |",
        f"| **Named Accords (`Accord` in title)** | {len(accords_titled)} | **{_rate(accords_titled, 'top1_hit_skin')}** | **{_rate(accords_titled, 'broad_hit_skin')}** | {_rate(accords_titled, 'top1_hit_blot')} | {_rate(accords_titled, 'broad_hit_blot')} |",
        f"| **100% Pure-Chemical Titled Subset** | {len(pure100_titled)} | **{_rate(pure100_titled, 'top1_hit_skin')}** | **{_rate(pure100_titled, 'broad_hit_skin')}** | {_rate(pure100_titled, 'top1_hit_blot')} | {_rate(pure100_titled, 'broad_hit_blot')} |",
        "",
        "---",
        "",
        "## 2. Real-World Stress-Test & Segmentation Health (`N = " + str(n_tot) + "`)",
        "",
        "| Health Check | Result | Notes |",
        "| :--- | ---: | :--- |",
        f"| **Runtime Crash-Free Rate** | **{n_tot}/{n_tot + len(errors)} ({100*n_tot/max(1,n_tot+len(errors)):.1f}%)** | Full Stage 1 -> 2 -> 3 -> UI grouping |",
        f"| **Skin `32°C` Faster/Lower Residual than Blotter `22°C`** | **{skin_faster_or_lower}/{n_tot} ({100*skin_faster_or_lower/max(1,n_tot):.1f}%)** | Physical substrate/temperature ordering |",
        f"| **Skin Active Phase Distribution** | `{dict(sorted(skin_phase_dist.items()))}` | 0=sub-thresh, 1=steady, 2=Top+Base, 3=Top+Heart+Base |",
        f"| **Blotter Active Phase Distribution** | `{dict(sorted(blot_phase_dist.items()))}` | 0=sub-thresh, 1=steady, 2=Top+Base, 3=Top+Heart+Base |",
        f"| **OAV Explosions (`oav_eff > 1e6`)** | **{len(oav_explosions)} ({100*len(oav_explosions)/max(1,n_tot):.1f}%)** | Top offenders: `{oav_mol_counts.most_common(6)}` |",
        f"| **Trace-Ingredient Hijacks (`<1%` wt -> `>=70%` occ @ `>=2h`)** | **{len(hijacks)} ({100*len(hijacks)/max(1,n_tot):.1f}%)** | Top offenders: `{hijack_mols.most_common(8)}` |",
        f"| **Zero-Width Tail Phases (`at 24h`)** | **{len(point_tails)} ({100*len(point_tails)/max(1,n_tot):.1f}%)** | UI grouping edge cases |",
        f"| **Premature Fade (`<1h`) / All Sub-Threshold** | **{len(premature_fades)} / {len(sub_thresh_all)}** | Formulas fading very quickly or completely silent |",
        "",
        "---",
        "",
        "## 3. Sample Named Accord Misses on Skin `32°C` (Top 20 for Debugging)",
        "| Formula | Expected (Title) | Predicted Skin Phases | Broad Hit? |",
        "| :--- | :--- | :--- | :---: |",
    ]
    for r in misses[:20]:
        ph_str = " -> ".join(f"{p['smell_name']} ({p['time_label']})" for p in r["skin"]["phases"])
        exp_str = ", ".join(x.split()[0] for x in r["title_targets"])
        lines.append(f"| {r['name']} | {exp_str} | {ph_str} | {'✓' if r['broad_hit_skin'] else '✗'} |")

    if hijacks:
        lines += [
            "",
            "## 4. Sample Trace-Ingredient Hijacks (`<1%` wt -> `>=70%` occ @ `>=2h`, Top 15)",
            "| Formula | Hijack Details | Skin Phases |",
            "| :--- | :--- | :--- |",
        ]
        for r in hijacks[:15]:
            ph_str = " -> ".join(f"{p['smell_name']} ({p['time_label']})" for p in r["skin"]["phases"])
            lines.append(f"| {r['name']} | `{r['skin']['trace_hijack']}` | {ph_str} |")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote benchmark JSON: {OUT_JSON}")
    print(f"Wrote benchmark report: {OUT_MD}")
    print(f"SUMMARY: Tested={n_tot}, Accords Top1(skin)={_rate(accords_titled,'top1_hit_skin')}, Broad(skin)={_rate(accords_titled,'broad_hit_skin')}, Hijacks={len(hijacks)}, PointTails={len(point_tails)}, OAV>1e6={len(oav_explosions)}")


if __name__ == "__main__":
    main()
