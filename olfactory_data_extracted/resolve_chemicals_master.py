#!/usr/bin/env python3
"""
Step 1: Build reusable chemical master table for the 650 Olfactorian formulas.

Resolves unique materials (focusing on pure aroma chemicals) to RDKit-verified
canonical SMILES using:
  1. Local workspace datasets (CAS and exact name lookup — zero network)
  2. PubChem PUG-REST batch lookup by existing PubChem CID URLs
  3. PubChem PUG-REST lookup by CAS number (and fallback chemical name)

Outputs:
  - olfactory_data_extracted/resolved_chemicals_master.csv
  - olfactory_data_extracted/resolved_formulas_summary.csv
"""

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "olfactory_data_extracted"
OUT_CHEM = DATA_DIR / "resolved_chemicals_master.csv"
OUT_FORM = DATA_DIR / "resolved_formulas_summary.csv"

NATURAL_OR_BASE_RE = re.compile(
    r"\b("
    r"oil|eo|e\.o\.|essential|absolute|abs\.?|resinoid|res\.?|co2|tincture|extract|"
    r"concrete|butter|balsam|oleoresin|distillate|essence|accord|base|specialty|"
    r"key accord|enfleurage|infusion|maceration|wax|gum|terpenes|fractions?|"
    r"redistilled|rectified|folded|deterpenated|furocoumarin|bergapten|"
    r"givaudan|firmenich|symrise|iff|mane|robertet|takasago|bedoukian base|"
    r"orris butter|ambergris|castoreum|civet|deer musk|oakmoss|treemoss|"
    r"olibanum|frankincense|myrrh|labdanum|benzoin|styrax|tolu|peru|"
    r"ylang|patchouli|vetiver|sandalwood|cedarwood|bergamot|neroli|petitgrain|"
    r"geranium|lavender|lavandin|rosemary|clary sage|cardamom|coriander|"
    r"cinnamon bark|clove bud|nutmeg|black pepper|pink pepper|ginger|"
    r"jasmine|tuberose|osmanthus|mimosa|rose otto|rose damascena|rose centifolia|"
    r"chamomile|immortelle|davana|galbanum|angelica|carrot seed|celery seed|"
    r"cypress|juniper|pine needle|fir balsam|spruce|eucalyptus|tea tree|"
    r"lemon|lime|grapefruit|mandarin|tangerine|sweet orange|bitter orange|blood orange|yuzu|"
    r"tonka bean|vanilla bean|cocoa|coffee|hay|tobacco|beeswax|seaweed|costus|cypriol|nagarmotha|guaiacwood|amyris|cabreuva|hinoki|ho wood|rosewood|palmarosa|lemongrass|citronella|litsea|verbena|peppermint|spearmint|basil|thyme|oregano|marjoram|tarragon|fennel|anise|star anise|bay|laurel|elemi|opoponax|copaiba|gurjun|birch tar|cade"
    r")\b",
    re.I,
)

# Exceptions: pure single chemicals whose common names contain a natural word above
PURE_CHEMICAL_EXCEPTIONS = re.compile(
    r"\b("
    r"acetal|acetate|alcohol|aldehyde|benzoate|butyrate|cinnamate|citrate|ester|ether|"
    r"formate|isobutyrate|ketone|lactone|nitrile|oxide|propionate|salicylate|valerate|"
    r"methyl|ethyl|propyl|butyl|amyl|hexyl|heptyl|octyl|nonyl|decyl|undecyl|dodecyl|"
    r"benzyl|phenyl|linalyl|geranyl|neryl|citronellyl|terpinyl|bornyl|cedryl|vetiveryl|"
    r"santalol|cedrol|patchoulol|eugenol|isoeugenol|vanillin|coumarin|menthol|thymol|"
    r"carvacrol|camphor|cineole|eucalyptol|limonene|pinene|myrcene|ocimene|terpinene|"
    r"terpinolene|caryophyllene|humulene|farnesol|nerolidol|bisabolol|guaiol|ambrox|"
    r"ambroxan|ambroxide|cetalox|norlimbanol|timberol|javanol|ebanol|polysantol|"
    r"sandalore|bacdanol|brahmanol|firsantol|hindinol|dartanol|iso e super|timbersilk|"
    r"vertofix|methyl cedryl|hedione|jasmonate|jasmone|cis-jasmone|indole|skatole|"
    r"helional|heliofresh|floralozone|calone|melonal|triplal|ligustral|stemone|"
    r"florosa|florol|mayol|lyral|lilial|bourgeonal|cyclamen aldehyde|hydroxycitronellal|"
    r"citral|citronellal|citronellol|geraniol|nerol|linalool|dihydromyrcenol|tetrahydrolinalool|"
    r"ethyl linalool|damascone|damascenone|ionone|irone|methyl ionone|isoraldeine|"
    r"galaxolide|tonalide|habanolide|ambrettolide|exaltolide|ethylene brassylate|"
    r"muscenone|muscone|civetone|velvione|romandolide|helvetolide|cashmeran|celestolide|"
    r"phantolide|traseolide|maltol|ethyl maltol|furaneol|sotolon|levistamel|maple furanone|"
    r"decalactone|undecalactone|dodecalactone|nonalactone|octalactone|heptalactone|"
    r"whiskey lactone|massoia lactone|methyl anthranilate|dimethyl anthranilate|"
    r"methyl benzoate|ethyl vanillin|heliotropin|piperonal|anisaldehyde|benzaldehyde|"
    r"cinnamaldehyde|hexyl cinnamic|amyl cinnamic|phenylacetaldehyde|cuminaldehyde|"
    r"safranal|safraleine|suederal|isobutyl quinoline|pyralone|guaiacol|creosol|"
    r"syringol|p-cresol|para cresol|methyl p-cresol|estragole|anethole|safrole|"
    r"carvone|menthone|pulegone|fenchone|thujone|nootkatone|valencene|longifolene|"
    r"cedrene|thujopsene|isolongifolanone|kephalis|karanal|okoumal|operanide|ambermax|"
    r"amber xtreme|z11|amberwood|ymber|trimofix|veramoss|evernyl|oakmoss synthetic|"
    r"methyl atrarate|atranol|chloroatranol|geosmin|terrasol|terranol|humus ether|"
    r"methyl pamplemousse|rhubafuran|rhubofix|manzanate|fructone|fraistone|raspberry ketone|"
    r"frambinone|allyl amyl glycolate|allyl caproate|allyl cyclohexyl|ethyl butyrate|"
    r"ethyl 2-methyl|isoamyl|cis-3-hexen|trans-2-hexen|leaf alcohol|galbascone|dynascone|"
    r"pharaone|undecavertol|violiff|folione|methyl octine|methyl heptine|neofolione|"
    r"padma|peonile|petalia|rosalva|rosaphen|rose oxide|nerol oxide|diphenyl oxide|"
    r"nerolin|yara yara|aurantiol|aubepine|cinnamic|hydrocinnamic|styralyl|styrallyl|"
    r"gardenol|verdox|vertacetal|fructalate|veloutone|nectaryl|peach pure|apricot|"
    r"aldeg|aldehyde c-|c-8|c-9|c-10|c-11|c-12|c-14|c-16|c-18|mna|intreleven|adona|"
    r"mandarine aldehyde|sinensal|lemonile|clon|clonen|geranodyle|citralva|"
    r"methyl laitone|bicyclononalactone|octahydrocoumarin|methyl coumarin|tonkarone|"
    r"sulfurol|thiomenthone|buchu|oxanthia|oxandrol|cassis base|filbertone|pyrazine|"
    r"acetyl|diacetyl|acetoin|butyric|isovaleric|hexanoic|octanoic|decanoic|indole|"
    r"dpg|ipm|tec|bb|benzyl benzoate|diethyl phthalate|triethyl citrate|ethanol|alcohol|"
    r"hercolyn|isopropyl myristate|dipropylene glycol|propylene glycol|ethanol"
    r")\b",
    re.I,
)

SOLVENT_NAMES = {
    "dipropylene glycol", "dpg", "ethanol", "perfumer's alcohol", "perfumers alcohol",
    "sda 40b", "triethyl citrate", "tec", "isopropyl myristate", "ipm",
    "benzyl benzoate", "diethyl phthalate", "dep", "propylene glycol", "dowanol",
    "hercolyn d", "fractionated coconut oil", "jojoba oil", "water", "distilled water",
}

CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")


def canonicalize_smiles(smi: Optional[str]) -> Optional[Tuple[str, float, bool]]:
    """Validate and canonicalize SMILES. Returns (can_smi, mw, had_dot) or None."""
    if not smi or not isinstance(smi, str):
        return None
    s = smi.strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    had_dot = "." in s
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    # Reject inorganic / tiny counterions only; if multi-fragment, take largest organic fragment
    if had_dot:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        org_frags = [f for f in frags if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
        if not org_frags:
            return None
        mol = max(org_frags, key=lambda m: m.GetNumHeavyAtoms())
    if mol.GetNumHeavyAtoms() < 2:
        return None
    try:
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        mw = float(Descriptors.MolWt(mol))
        return can, round(mw, 2), had_dot
    except Exception:
        return None


def norm_name(name: str) -> str:
    s = str(name or "").strip().lower()
    s = re.sub(r"\s*\([^)]*%[^)]*\)", "", s)  # strip "(10% in DPG)" etc.
    s = re.sub(r"\s+\d+(?:\.\d+)?%.*$", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def build_local_lookup() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Scan local AuraSense datasets for verified CAS->SMILES and name->SMILES."""
    cas_map: Dict[str, str] = {}
    name_map: Dict[str, str] = {}

    csv_candidates = list(ROOT.glob("v3_stage*/data/*.csv")) + list((ROOT / "data_pipeline").rglob("*.csv"))
    for p in sorted(csv_candidates):
        try:
            hdr = pd.read_csv(p, nrows=2)
            cols_l = {c.lower(): c for c in hdr.columns}
            smi_col = cols_l.get("canonical_smiles") or cols_l.get("smiles") or cols_l.get("isomeric_smiles")
            if not smi_col:
                continue
            cas_cols = [cols_l[k] for k in ("cas", "cas_number", "cas_no", "cas_rn") if k in cols_l]
            name_cols = [cols_l[k] for k in ("name", "molecule", "common_name", "chemical_name", "iupac_name", "material_name") if k in cols_l]
            use_cols = list(dict.fromkeys([smi_col] + cas_cols + name_cols))
            df = pd.read_csv(p, usecols=use_cols, low_memory=False)
            for row in df.itertuples(index=False):
                row_dict = dict(zip(use_cols, row))
                smi_raw = row_dict.get(smi_col)
                if pd.isna(smi_raw):
                    continue
                res = canonicalize_smiles(str(smi_raw))
                if not res:
                    continue
                can_smi = res[0]
                for cc in cas_cols:
                    cv = row_dict.get(cc)
                    if pd.notna(cv):
                        cstr = str(cv).strip()
                        if CAS_RE.match(cstr) and cstr not in cas_map:
                            cas_map[cstr] = can_smi
                for nc in name_cols:
                    nv = row_dict.get(nc)
                    if pd.notna(nv):
                        nkey = norm_name(str(nv))
                        if nkey and nkey not in name_map:
                            name_map[nkey] = can_smi
        except Exception:
            continue

    # Also scan benchmarks/calibrate_expanded_vocabulary.py & web_app/server.py KNOWN_SMILES_NAMES
    try:
        sys.path.insert(0, str(ROOT))
        from benchmarks.calibrate_expanded_vocabulary import REPRESENTATIVE_SMILES
        for k, v in REPRESENTATIVE_SMILES.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, tuple) and len(item) >= 2:
                        res = canonicalize_smiles(item[1])
                        if res:
                            name_map.setdefault(norm_name(item[0]), res[0])
    except Exception:
        pass

    return cas_map, name_map


def http_get_json(url: str, timeout: float = 15.0, retries: int = 3) -> Optional[Dict[str, Any]]:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AuraSense-Research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(0.8 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_pubchem_by_cids(cids: List[int]) -> Dict[int, str]:
    """Batch fetch SMILES from PubChem by CID (chunks of 50)."""
    out: Dict[int, str] = {}
    uniq = sorted(set(cids))
    for i in range(0, len(uniq), 50):
        chunk = uniq[i : i + 50]
        cid_str = ",".join(str(c) for c in chunk)
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/"
            f"IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON"
        )
        data = http_get_json(url, timeout=20.0)
        if data and "PropertyTable" in data:
            for prop in data["PropertyTable"].get("Properties", []):
                cid = int(prop["CID"])
                smi = (
                    prop.get("IsomericSMILES")
                    or prop.get("SMILES")
                    or prop.get("CanonicalSMILES")
                    or prop.get("ConnectivitySMILES")
                )
                if smi:
                    out[cid] = smi
        time.sleep(0.25)
    return out


def fetch_pubchem_by_identifier(ident: str) -> Optional[Tuple[str, Optional[int]]]:
    """Fetch SMILES + CID from PubChem by CAS number or chemical name."""
    enc = urllib.parse.quote(ident.strip(), safe="")
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{enc}/property/"
        f"IsomericSMILES,CanonicalSMILES,ConnectivitySMILES/JSON"
    )
    data = http_get_json(url, timeout=15.0, retries=3)
    if data and "PropertyTable" in data:
        props = data["PropertyTable"].get("Properties", [])
        if props:
            p0 = props[0]
            smi = (
                p0.get("IsomericSMILES")
                or p0.get("SMILES")
                or p0.get("CanonicalSMILES")
                or p0.get("ConnectivitySMILES")
            )
            cid = p0.get("CID")
            if smi:
                return smi, int(cid) if cid is not None else None
    return None


def classify_material(name: str, main_name: str, is_solv: bool, has_pc: bool) -> str:
    combined = f"{main_name or ''} {name or ''}".strip()
    nn = norm_name(combined)
    if is_solv or nn in SOLVENT_NAMES:
        return "solvent"
    # If explicitly has a PubChem compound URL and isn't obviously a natural oil/extract
    if has_pc and not re.search(r"\b(oil|absolute|resinoid|co2|extract|tincture|concrete|butter|balsam|accord|base)\b", combined, re.I):
        return "pure_chemical"
    # Check pure chemical suffix/keyword exceptions BEFORE natural list
    has_pure_kw = bool(PURE_CHEMICAL_EXCEPTIONS.search(combined))
    has_nat_kw = bool(NATURAL_OR_BASE_RE.search(combined))
    # Explicit natural extraction words always win (e.g., "Lavender Oil", "Jasmine Absolute", "Rose Otto", "Bergamot EO")
    if re.search(r"\b(oil|eo|e\.o\.|essential|absolute|abs\.?|resinoid|co2|tincture|extract|concrete|butter|balsam|oleoresin|distillate|accord|base|terpenes|folded|furocoumarin|specialty|captive)\b", combined, re.I):
        # Except "Rose Oxide", "Leaf Alcohol", "Phenyl Ethyl Alcohol", "Balsam" etc. - check if pure ester/alcohol/oxide
        if not re.search(r"\b(oil|eo|e\.o\.|absolute|abs\.?|resinoid|co2|tincture|extract|concrete|oleoresin|accord|base)\b", combined, re.I) and has_pure_kw:
            return "pure_chemical"
        return "natural_or_base"
    if has_pure_kw:
        return "pure_chemical"
    if has_nat_kw:
        return "natural_or_base"
    return "pure_chemical"


def main():
    t0 = time.time()
    print("[1/5] Loading formula_ingredients.csv...")
    df_ing = pd.read_csv(DATA_DIR / "formula_ingredients.csv")
    df_f = pd.read_csv(DATA_DIR / "formulas.csv")

    # Build canonical grouping key: main_material_cas if present, else main_material_id, else normalized material_name
    def _group_key(row) -> str:
        cas = str(row["main_material_cas"]).strip() if pd.notna(row["main_material_cas"]) else ""
        if CAS_RE.match(cas):
            return f"CAS:{cas}"
        mid = str(row["main_material_id"]).strip() if pd.notna(row["main_material_id"]) else ""
        if mid:
            return f"MID:{mid}"
        return f"NAME:{norm_name(row['material_name'])}"

    df_ing["chem_key"] = df_ing.apply(_group_key, axis=1)

    # Aggregate unique materials
    records = []
    for key, grp in df_ing.groupby("chem_key"):
        cas = ""
        cas_vals = grp["main_material_cas"].dropna().astype(str).str.strip()
        cas_vals = [c for c in cas_vals if CAS_RE.match(c)]
        if cas_vals:
            cas = Counter(cas_vals).most_common(1)[0][0]

        mid_vals = grp["main_material_id"].dropna().astype(str).str.strip().tolist()
        mid = Counter(mid_vals).most_common(1)[0][0] if mid_vals else ""

        mnames = grp["main_material_name"].dropna().astype(str).str.strip().tolist()
        raw_names = grp["material_name"].dropna().astype(str).str.strip().tolist()
        main_name = Counter(mnames).most_common(1)[0][0] if mnames else (Counter(raw_names).most_common(1)[0][0] if raw_names else "")
        disp_name = Counter(raw_names).most_common(1)[0][0] if raw_names else main_name

        # PubChem CID
        pc_cid = None
        pc_urls = grp["main_material_pubchem_url"].dropna().astype(str).tolist()
        for u in pc_urls:
            m = re.search(r"/compound/(\d+)", u)
            if m:
                pc_cid = int(m.group(1))
                break

        is_solv = bool(grp["is_solvent"].fillna(False).astype(bool).mean() >= 0.5)
        mat_class = classify_material(disp_name, main_name, is_solv, pc_cid is not None)

        # Dosage stats across active occurrences
        ppts = grp["active_parts_per_1000"].dropna().astype(float)
        ppts = ppts[ppts > 0]
        if len(ppts) == 0:
            ppts = grp["weight_pct"].dropna().astype(float) * 10.0
            ppts = ppts[ppts > 0]

        # Pyramid votes
        pyrs = [str(p).strip().lower() for p in grp["pyramid"].dropna() if str(p).strip()]
        pyr_counts = Counter(pyrs)
        maj_pyr = pyr_counts.most_common(1)[0][0] if pyr_counts else ""
        maj_pyr_frac = (pyr_counts[maj_pyr] / len(pyrs)) if pyrs else 0.0

        # Odor descriptions
        odors = grp["main_material_odor"].dropna().astype(str).str.strip().tolist()
        odor_desc = max(odors, key=len) if odors else ""
        osums = grp["main_material_odor_summary"].dropna().astype(str).str.strip().tolist()
        odor_sum = max(osums, key=len) if osums else ""

        ifra_vals = grp["main_material_ifra_cat4"].dropna().astype(float).tolist()
        ifra_cat4 = float(np.median(ifra_vals)) if ifra_vals else np.nan

        records.append({
            "chem_key": key,
            "cas": cas,
            "main_material_id": mid,
            "main_material_name": main_name,
            "common_name": disp_name,
            "material_class": mat_class,
            "pubchem_cid": pc_cid,
            "formula_count": int(grp["formula_slug"].nunique()),
            "row_count": int(len(grp)),
            "median_ppt": round(float(np.median(ppts)), 4) if len(ppts) else np.nan,
            "mean_ppt": round(float(np.mean(ppts)), 4) if len(ppts) else np.nan,
            "p10_ppt": round(float(np.percentile(ppts, 10)), 4) if len(ppts) else np.nan,
            "p90_ppt": round(float(np.percentile(ppts, 90)), 4) if len(ppts) else np.nan,
            "majority_pyramid": maj_pyr,
            "pyramid_votes": len(pyrs),
            "pyramid_agreement": round(maj_pyr_frac, 3),
            "ifra_cat4_pct": ifra_cat4,
            "odor_summary": odor_sum[:400],
            "odor_description": odor_desc[:600],
            "smiles": "",
            "mw": np.nan,
            "resolution_source": "unresolved",
        })

    df_chem = pd.DataFrame(records).sort_values("formula_count", ascending=False).reset_index(drop=True)
    print(f"Unique material keys: {len(df_chem)}")
    print("Material class breakdown:", df_chem["material_class"].value_counts().to_dict())

    # 2. Local lookup
    print("[2/5] Matching against local AuraSense chemical tables...")
    cas_map, name_map = build_local_lookup()
    print(f"  Local lookup loaded: {len(cas_map)} CAS, {len(name_map)} names")

    for idx, row in df_chem.iterrows():
        if row["material_class"] == "natural_or_base":
            continue
        smi = None
        src = None
        if row["cas"] and row["cas"] in cas_map:
            smi, src = cas_map[row["cas"]], "local_cas"
        else:
            for nm in (row["main_material_name"], row["common_name"]):
                nk = norm_name(nm)
                if nk in name_map:
                    smi, src = name_map[nk], "local_name"
                    break
        if smi:
            can = canonicalize_smiles(smi)
            if can:
                df_chem.at[idx, "smiles"] = can[0]
                df_chem.at[idx, "mw"] = can[1]
                df_chem.at[idx, "resolution_source"] = src

    n_local = (df_chem["smiles"] != "").sum()
    print(f"  Resolved locally: {n_local}")

    # 3. PubChem batch by existing CID
    need_cid_mask = (df_chem["smiles"] == "") & (df_chem["material_class"] != "natural_or_base") & df_chem["pubchem_cid"].notna()
    cids_to_fetch = df_chem.loc[need_cid_mask, "pubchem_cid"].astype(int).tolist()
    print(f"[3/5] Batch-fetching {len(set(cids_to_fetch))} PubChem CIDs...")
    if cids_to_fetch:
        cid_smiles = fetch_pubchem_by_cids(cids_to_fetch)
        for idx in df_chem.index[need_cid_mask]:
            cid = int(df_chem.at[idx, "pubchem_cid"])
            smi_raw = cid_smiles.get(cid)
            if smi_raw:
                can = canonicalize_smiles(smi_raw)
                if can:
                    df_chem.at[idx, "smiles"] = can[0]
                    df_chem.at[idx, "mw"] = can[1]
                    df_chem.at[idx, "resolution_source"] = "pubchem_cid"
    n_after_cid = (df_chem["smiles"] != "").sum()
    print(f"  Resolved after PubChem CID batch: {n_after_cid} (+{n_after_cid - n_local})")

    # 4. PubChem lookup by CAS (and fallback clean name) for remaining pure chemicals & solvents
    # Prioritize all rows with a CAS number, plus unlinked pure chemicals used in >=2 formulas
    need_web_mask = (
        (df_chem["smiles"] == "")
        & (df_chem["material_class"] != "natural_or_base")
        & ((df_chem["cas"] != "") | (df_chem["formula_count"] >= 2))
    )
    web_indices = df_chem.index[need_web_mask].tolist()
    print(f"[4/5] Querying PubChem by CAS/name for {len(web_indices)} remaining chemicals...")

    def _resolve_one(idx: int) -> Tuple[int, Optional[str], Optional[float], Optional[int], str]:
        cas = df_chem.at[idx, "cas"]
        mname = df_chem.at[idx, "main_material_name"]
        cname = df_chem.at[idx, "common_name"]
        # Try CAS first
        if cas:
            res = fetch_pubchem_by_identifier(cas)
            if res:
                can = canonicalize_smiles(res[0])
                if can:
                    return idx, can[0], can[1], res[1], "pubchem_cas"
        # Try clean main_material_name then common_name
        tried = set()
        for nm in (mname, cname):
            clean_nm = re.sub(r"\s*\([^)]*\)", "", str(nm or "")).strip()
            clean_nm = re.sub(r"\s+\d+(?:\.\d+)?%.*$", "", clean_nm).strip()
            if clean_nm and len(clean_nm) >= 3 and clean_nm.lower() not in tried:
                tried.add(clean_nm.lower())
                res = fetch_pubchem_by_identifier(clean_nm)
                if res:
                    can = canonicalize_smiles(res[0])
                    if can:
                        return idx, can[0], can[1], res[1], "pubchem_name"
        return idx, None, None, None, "unresolved"

    resolved_web = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_resolve_one, i) for i in web_indices]
        for k, fut in enumerate(as_completed(futs), 1):
            idx, smi, mw, cid, src = fut.result()
            if smi:
                df_chem.at[idx, "smiles"] = smi
                df_chem.at[idx, "mw"] = mw
                if pd.isna(df_chem.at[idx, "pubchem_cid"]) and cid is not None:
                    df_chem.at[idx, "pubchem_cid"] = cid
                df_chem.at[idx, "resolution_source"] = src
                resolved_web += 1
            if k % 100 == 0 or k == len(web_indices):
                print(f"    progress {k}/{len(web_indices)} (newly resolved={resolved_web})")

    df_chem.to_csv(OUT_CHEM, index=False)

    # 5. Compute per-formula SMILES active-mass coverage
    print("[5/5] Computing per-formula resolved SMILES coverage...")
    key_to_smi = dict(zip(df_chem["chem_key"], df_chem["smiles"]))
    key_to_cls = dict(zip(df_chem["chem_key"], df_chem["material_class"]))

    df_ing["resolved_smiles"] = df_ing["chem_key"].map(key_to_smi).fillna("")
    df_ing["resolved_class"] = df_ing["chem_key"].map(key_to_cls).fillna("unresolved")

    non_solv = df_ing[(~df_ing["is_solvent"].fillna(False).astype(bool)) & (df_ing["resolved_class"] != "solvent")].copy()
    form_rows = []
    meta_map = df_f.set_index("slug").to_dict(orient="index")
    for slug, grp in non_solv.groupby("formula_slug"):
        w = grp["active_amount_g"].fillna(0.0)
        if w.sum() <= 0:
            w = grp["amount_g"].fillna(0.0)
        tot_w = max(1e-9, float(w.sum()))
        has_smi = grp["resolved_smiles"] != ""
        smi_cov = float(w[has_smi].sum()) / tot_w
        n_tot = len(grp)
        n_res = int(has_smi.sum())
        nat_cov = float(w[grp["resolved_class"] == "natural_or_base"].sum()) / tot_w
        m = meta_map.get(slug, {})
        form_rows.append({
            "slug": slug,
            "name": m.get("name", slug),
            "classification": m.get("classification", ""),
            "n_active_ingredients": n_tot,
            "n_resolved_smiles": n_res,
            "smiles_mass_coverage": round(smi_cov, 4),
            "natural_mass_fraction": round(nat_cov, 4),
            "is_accord": bool(re.search(r"\baccord\b", str(m.get("name", "")), re.I)),
            "summary": str(m.get("summary", ""))[:300],
            "tags": str(m.get("tags", "")),
        })

    df_form_out = pd.DataFrame(form_rows).sort_values("smiles_mass_coverage", ascending=False).reset_index(drop=True)
    df_form_out.to_csv(OUT_FORM, index=False)

    # Summary print
    pure_df = df_chem[df_chem["material_class"] == "pure_chemical"]
    pure_cas = pure_df[pure_df["cas"] != ""]
    print("\n================ STEP 1 RESOLUTION SUMMARY ================")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print(f"Total unique material keys: {len(df_chem)}")
    print(f"  Pure chemicals (all):        {len(pure_df)} -> resolved={int((pure_df['smiles']!='').sum())} ({100*(pure_df['smiles']!='').mean():.1f}%)")
    print(f"  Pure chemicals (with CAS):   {len(pure_cas)} -> resolved={int((pure_cas['smiles']!='').sum())} ({100*(pure_cas['smiles']!='').mean():.1f}%)")
    print(f"  Naturals / oils / bases:     {int((df_chem['material_class']=='natural_or_base').sum())}")
    print(f"  Solvents:                    {int((df_chem['material_class']=='solvent').sum())} (resolved={int(((df_chem['material_class']=='solvent')&(df_chem['smiles']!='')).sum())})")
    print("  Resolution sources:", df_chem["resolution_source"].value_counts().to_dict())
    print(f"\nPer-formula SMILES active-mass coverage (N={len(df_form_out)}):")
    print(f"  100% resolved:  {int((df_form_out['smiles_mass_coverage'] >= 0.999).sum())}")
    print(f"  >=95% resolved: {int((df_form_out['smiles_mass_coverage'] >= 0.95).sum())}")
    print(f"  >=90% resolved: {int((df_form_out['smiles_mass_coverage'] >= 0.90).sum())}")
    print(f"  >=80% resolved: {int((df_form_out['smiles_mass_coverage'] >= 0.80).sum())}")
    print(f"  Median coverage: {df_form_out['smiles_mass_coverage'].median()*100:.1f}%")
    print(f"  Accords >=90% resolved: {int(((df_form_out['smiles_mass_coverage'] >= 0.90) & df_form_out['is_accord']).sum())}")
    print(f"\nSaved: {OUT_CHEM}")
    print(f"Saved: {OUT_FORM}")


if __name__ == "__main__":
    main()
