#!/usr/bin/env python3
"""
Milestone 1.1: Build Master Physical Escape Dataset (Cleaned & Calibrated)
Aggregates curated thermodynamic escape targets:
- log_vp_mmHg: Log10 vapor pressure in mmHg at 25°C from OPERA (3,945 molecules + 2,819 QR SDF)
- bp_celsius: Experimental boiling point in °C (2,426 molecules + 5,434 QR SDF)
- log_koa: Experimental Octanol-Air partition coefficient (critical for skin retention)
- log_hl_atm_m3_mol: Log10 Henry's Law constant (critical for Model 3 / mucus crossing)
- Abraham 2012 Olfactory Descriptors (E, S, A, B, L, V, Log(1/ODT))
- RDKit physicochemical descriptors (MW, LogP, TPSA, HBD, HBA, FSG air diffusion volume)
"""

import os
import zipfile
import io
import urllib.request
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OPERA_ZIP = os.path.join(DATA_DIR, "OPERA_Data.zip")
OUTPUT_CSV = os.path.join(DATA_DIR, "master_physical_escape_dataset.csv")

def extract_opera_properties():
    print(f"Reading OPERA zip: {OPERA_ZIP}")
    records = {}

    with zipfile.ZipFile(OPERA_ZIP, "r") as z:
        # 1. Vapor Pressure from VP_2.9_update.csv (already log10(mmHg)!)
        with z.open("VP_2.9_update.csv") as f:
            vp_df = pd.read_csv(f)
            print(f"Loaded VP_2.9_update.csv records: {len(vp_df)}")
            for _, row in vp_df.iterrows():
                smi = row.get("Canonical_QSARr")
                if not smi or pd.isna(smi):
                    smi = row.get("Original_SMILES")
                val = row.get("value_point_estimate")
                if pd.notna(smi) and pd.notna(val):
                    rec = records.setdefault(smi, {})
                    rec["log_vp_mmHg"] = float(val)
                    rec["cas"] = row.get("CASRN")
                    rec["name"] = row.get("PREFERRED_NAME")

        # Also pull from VP_QR.sdf for maximum chemical coverage
        with z.open("VP_QR.sdf") as f:
            suppl = Chem.ForwardSDMolSupplier(f)
            for mol in suppl:
                if mol is not None:
                    smi = mol.GetProp("Canonical_QSARr") if mol.HasProp("Canonical_QSARr") else None
                    if not smi and mol.HasProp("Original_SMILES"):
                        smi = mol.GetProp("Original_SMILES")
                    if smi and mol.HasProp("LogVP"):
                        try:
                            val = float(mol.GetProp("LogVP"))
                            rec = records.setdefault(smi, {})
                            if "log_vp_mmHg" not in rec or pd.isna(rec["log_vp_mmHg"]):
                                rec["log_vp_mmHg"] = val
                            if "name" not in rec and mol.HasProp("preferred_name"):
                                rec["name"] = mol.GetProp("preferred_name")
                            if "cas" not in rec and mol.HasProp("CAS"):
                                rec["cas"] = mol.GetProp("CAS")
                        except ValueError:
                            pass

        # 2. Boiling Point (BP in Celsius)
        with z.open("BP_2.9_update.csv") as f:
            bp_df = pd.read_csv(f)
            print(f"Loaded BP_2.9_update.csv records: {len(bp_df)}")
            for _, row in bp_df.iterrows():
                smi = row.get("Canonical_QSARr")
                if not smi or pd.isna(smi):
                    smi = row.get("Original_SMILES")
                val = row.get("value_point_estimate")
                if pd.notna(smi) and pd.notna(val):
                    records.setdefault(smi, {})["bp_celsius"] = float(val)

        with z.open("BP_QR.sdf") as f:
            suppl = Chem.ForwardSDMolSupplier(f)
            for mol in suppl:
                if mol is not None:
                    smi = mol.GetProp("Canonical_QSARr") if mol.HasProp("Canonical_QSARr") else None
                    if not smi and mol.HasProp("Original_SMILES"):
                        smi = mol.GetProp("Original_SMILES")
                    if smi and mol.HasProp("BP"):
                        try:
                            val = float(mol.GetProp("BP"))
                            rec = records.setdefault(smi, {})
                            if "bp_celsius" not in rec or pd.isna(rec["bp_celsius"]):
                                rec["bp_celsius"] = val
                        except ValueError:
                            pass

        # 3. Octanol-Air Partition (KOA from KOA_QR.sdf)
        with z.open("KOA_QR.sdf") as f:
            suppl = Chem.ForwardSDMolSupplier(f)
            koa_count = 0
            for mol in suppl:
                if mol is not None:
                    smi = mol.GetProp("Canonical_QSARr") if mol.HasProp("Canonical_QSARr") else None
                    if not smi and mol.HasProp("Original_SMILES"):
                        smi = mol.GetProp("Original_SMILES")
                    if smi and mol.HasProp("LogKOA"):
                        try:
                            val = float(mol.GetProp("LogKOA"))
                            records.setdefault(smi, {})["log_koa"] = val
                            koa_count += 1
                        except ValueError:
                            pass
            print(f"Loaded KOA records: {koa_count}")

        # 4. Henry's Law (HL in log10(atm-m3/mol))
        with z.open("HL_2.9_update.csv") as f:
            hl_df = pd.read_csv(f)
            print(f"Loaded HL_2.9_update.csv records: {len(hl_df)}")
            for _, row in hl_df.iterrows():
                smi = row.get("Canonical_QSARr")
                if not smi or pd.isna(smi):
                    smi = row.get("Original_SMILES")
                val = row.get("value_point_estimate")
                if pd.notna(smi) and pd.notna(val):
                    records.setdefault(smi, {})["log_hl_atm_m3_mol"] = float(val)

    print(f"Total unique molecules aggregated from OPERA: {len(records)}")
    return records

def download_abraham_dataset():
    print("Downloading Abraham 2012 Olfactory & Solvation Descriptors...")
    beh_url = "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/abraham_2012/behavior.csv"
    mol_url = "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/abraham_2012/molecules.csv"
    try:
        req_b = urllib.request.Request(beh_url, headers={"User-Agent": "Mozilla/5.0"})
        req_m = urllib.request.Request(mol_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req_b) as resp_b, urllib.request.urlopen(req_m) as resp_m:
            df_b = pd.read_csv(io.StringIO(resp_b.read().decode("utf-8", errors="ignore")))
            df_m = pd.read_csv(io.StringIO(resp_m.read().decode("utf-8", errors="ignore")))
        merged = pd.merge(df_b, df_m, left_on="Stimulus", right_on="CID", how="inner")
        print(f"Loaded {len(merged)} Abraham experimental records.")
        return merged
    except Exception as e:
        print(f"Failed to fetch Abraham dataset: {e}")
        return None

def compute_rdkit_features(mol):
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    mr = Crippen.MolMR(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    fsp3 = Lipinski.FractionCSP3(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()
    
    # Fuller-Schettler-Giddings (FSG) Atomic Diffusion Volume Estimate
    vol_sum = 0.0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym == 'C': vol_sum += 16.5
        elif sym == 'H': vol_sum += 1.98
        elif sym == 'O': vol_sum += 5.48
        elif sym == 'N': vol_sum += 5.69
        elif sym == 'S': vol_sum += 17.0
        elif sym == 'Cl': vol_sum += 19.5
        elif sym == 'F': vol_sum += 5.48
        elif sym == 'Br': vol_sum += 21.0
        elif sym == 'I': vol_sum += 27.0
        else: vol_sum += 15.0
    
    return {
        "mw": mw,
        "logp": logp,
        "molar_refractivity": mr,
        "tpsa": tpsa,
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot_bonds,
        "fsp3": fsp3,
        "heavy_atoms": heavy_atoms,
        "fsg_diffusion_vol": vol_sum
    }

def main():
    opera_dict = extract_opera_properties()
    abraham_df = download_abraham_dataset()
    
    # Merge Abraham records into master
    if abraham_df is not None:
        for _, row in abraham_df.iterrows():
            smi = row.get("IsomericSMILES")
            if pd.notna(smi):
                rec = opera_dict.setdefault(smi, {})
                rec["abraham_E"] = row.get("E")
                rec["abraham_S"] = row.get("S")
                rec["abraham_A"] = row.get("A")
                rec["abraham_B"] = row.get("B")
                rec["abraham_L"] = row.get("L")
                rec["abraham_V"] = row.get("V")
                rec["log_inv_odt"] = row.get("Log (1/ODT)")
                if "name" not in rec or pd.isna(rec["name"]):
                    rec["name"] = row.get("name")

    rows = []
    print("Standardizing molecules and extracting RDKit descriptors...")
    for smi, props in opera_dict.items():
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
            feat = compute_rdkit_features(mol)
            if feat is None:
                continue
            
            row = {
                "smiles": can_smi,
                "name": props.get("name", ""),
                "cas": props.get("cas", ""),
                "log_vp_mmHg": props.get("log_vp_mmHg", np.nan),
                "bp_celsius": props.get("bp_celsius", np.nan),
                "log_koa": props.get("log_koa", np.nan),
                "log_hl_atm_m3_mol": props.get("log_hl_atm_m3_mol", np.nan),
                "abraham_E": props.get("abraham_E", np.nan),
                "abraham_S": props.get("abraham_S", np.nan),
                "abraham_A": props.get("abraham_A", np.nan),
                "abraham_B": props.get("abraham_B", np.nan),
                "abraham_L": props.get("abraham_L", np.nan),
                "abraham_V": props.get("abraham_V", np.nan),
                "log_inv_odt": props.get("log_inv_odt", np.nan),
                **feat
            }
            rows.append(row)
        except Exception:
            continue

    df_master = pd.DataFrame(rows)
    df_master = df_master.groupby("smiles").first().reset_index()
    print("="*60)
    print(f"Final Cleaned Master Dataset Shape: {df_master.shape}")
    print(f"Molecules with log_vp_mmHg : {df_master['log_vp_mmHg'].notna().sum():>5d}")
    print(f"Molecules with bp_celsius   : {df_master['bp_celsius'].notna().sum():>5d}")
    print(f"Molecules with log_koa      : {df_master['log_koa'].notna().sum():>5d}")
    print(f"Molecules with log_hl       : {df_master['log_hl_atm_m3_mol'].notna().sum():>5d}")
    print(f"Molecules with Abraham desc : {df_master['abraham_A'].notna().sum():>5d}")
    print("="*60)
    
    df_master.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved master physical escape dataset to:\n  {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
