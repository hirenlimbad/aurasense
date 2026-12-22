"""
Pillar 3 (v4): UNIFAC Functional-Group Activity Coefficient Engine
==================================================================
Computes composition- and temperature-dependent non-ideal activity coefficients
gamma_i(x(t), T) for multi-component perfumery mixtures using RDKit SMARTS
group decomposition and the Fredenslund-Jones-Prausnitz (1975) UNIFAC model:

    ln(gamma_i) = ln(gamma_i^C) + ln(gamma_i^R)

Where:
  - gamma_i^C (combinatorial): molecular volume (r_i) & surface area (q_i) mismatch
    between volatile top notes and bulky sesquiterpene/macrocyclic fixatives.
  - gamma_i^R (residual): energetic group-group interactions a_{mn} across:
      0: CHn (aliphatic alkane/terpene backbone)
      1: C=C (alkene unsaturation)
      2: ACH (aromatic ring)
      3: OH (aliphatic alcohol)
      4: ACOH (phenolic OH)
      5: CCOO (ester / lactone)
      6: CHO_CO (aldehyde / ketone)
      7: O_ETHER (ether / cyclic ether / acetal)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem

# UNIFAC subgroup volume (R_k) and surface area (Q_k) parameters (Hansen et al. / Gmehling)
_GROUP_NAMES = [
    "CHn", "C=C", "ACH", "OH", "ACOH", "CCOO", "CHO_CO", "O_ETHER", "H2O",
    "N_AR", "CN", "S_THIO",
]
_R_K = np.array([0.85, 1.15, 0.53, 1.00, 0.89, 1.38, 0.99, 0.91, 0.92, 0.90, 1.87, 1.65], dtype=np.float64)
_Q_K = np.array([0.75, 0.98, 0.40, 1.20, 0.68, 1.20, 0.95, 0.78, 1.40, 0.72, 1.72, 1.40], dtype=np.float64)

# Pairwise group interaction matrix a_{mn} (Kelvin): Psi_{mn} = exp(-a_{mn} / T)
# Positive a_{mn} -> repulsion (gamma > 1, faster escape of mismatching solute)
# Negative a_{mn} -> attraction / H-bond complexation (gamma < 1, mutual fixation)
_A_MN = np.array([
    # CHn    C=C    ACH     OH    ACOH   CCOO  CHO_CO O_ETHER   H2O    N_AR     CN   S_THIO
    [  0.0,  25.0,  61.1, 986.5, 920.0, 232.1, 476.4, 251.5, 1318.0, 145.0, 597.0, 184.0],  # CHn
    [ 15.0,   0.0,  38.8, 693.9, 650.0,  71.2, 265.0, 214.5,  599.6, 110.0, 336.9, 120.0],  # C=C
    [-11.1, -18.0,   0.0, 636.1, 580.0,  5.99,  25.8,  32.1,  903.8,  35.0, 212.5,  65.0],  # ACH
    [156.4, 180.0,  89.6,   0.0, -45.0, -15.0, -65.0,  28.0, -229.1,-180.0, 185.4,  85.0],  # OH
    [140.0, 160.0,  75.0, -45.0,   0.0, -85.0, -95.0, -30.0, -350.0,-220.0, 140.0,  60.0],  # ACOH
    [114.8,  95.0,  85.8,  45.0, -75.0,   0.0, -40.0, -20.0,  200.8,  45.0, -26.0,  40.0],  # CCOO
    [ 26.8,  45.0, 140.1, -55.0, -80.0, -35.0,   0.0, -15.0,  255.0,  20.0,  65.0,  30.0],  # CHO_CO
    [ 83.4,  65.0,  52.1, 237.7, -25.0, -15.0, -10.0,   0.0,  540.5,  30.0,  80.0,  35.0],  # O_ETHER
    [300.0, 496.1, 362.3, 353.5, 324.5,  72.9, 120.0, 314.7,    0.0, 110.0, 242.8, 620.0],  # H2O
    [-10.0, -15.0, -25.0,-120.0,-160.0, -20.0, -10.0, -10.0,  150.0,   0.0,  45.0,  20.0],  # N_AR
    [ 24.8,  45.0, -22.9, 120.0,  90.0, -30.0,  10.0,  25.0,  112.6,  30.0,   0.0,  50.0],  # CN
    [ 52.0,  40.0,  15.0,  95.0,  70.0,  20.0,  15.0,  20.0,  480.0,  15.0,  40.0,   0.0],  # S_THIO
], dtype=np.float64)

_SMARTS_PATTERNS = {
    "OH": Chem.MolFromSmarts("[OX2H][CX4]"),
    "ACOH": Chem.MolFromSmarts("[OX2H]c1ccccc1"),
    "CCOO": Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]"),
    "CHO_CO": Chem.MolFromSmarts("[CX3]=[OX1]"),
    "O_ETHER": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "C=C": Chem.MolFromSmarts("[CX3]=[CX3]"),
    "ACH": Chem.MolFromSmarts("c1ccccc1"),
    "N_AR": Chem.MolFromSmarts("[#7;a]"),
    "CN": Chem.MolFromSmarts("[CX2]#[NX1]"),
    "S_THIO": Chem.MolFromSmarts("[#16X2]"),
}


def decompose_unifac_groups(smiles: str) -> np.ndarray:
    """Decomposes a SMILES string into the 12 UNIFAC functional-group counts."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        arr = np.zeros(len(_GROUP_NAMES), dtype=np.float64)
        arr[0] = 6.0
        return arr

    counts = np.zeros(len(_GROUP_NAMES), dtype=np.float64)
    # Explicit water detection (single heavy oxygen atom)
    if mol.GetNumHeavyAtoms() == 1 and mol.GetAtomWithIdx(0).GetSymbol() == "O":
        counts[8] = 1.0
        return counts
    n_oh = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["OH"]))
    n_acoh = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["ACOH"]))
    n_ester = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["CCOO"]))
    # Aldehydes + ketones excluding ester carbonyls
    n_co_all = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["CHO_CO"]))
    n_cho_co = max(0, n_co_all - n_ester)
    n_ether_all = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["O_ETHER"]))
    n_ether = max(0, n_ether_all - n_ester)
    n_cc = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["C=C"]))
    n_ar = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic() and atom.GetSymbol() == "C")
    n_aliph_c = sum(1 for atom in mol.GetAtoms() if not atom.GetIsAromatic() and atom.GetSymbol() == "C")
    n_n_ar = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["N_AR"]))
    n_cn = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["CN"]))
    n_s = len(mol.GetSubstructMatches(_SMARTS_PATTERNS["S_THIO"]))
    n_chn = max(1, n_aliph_c - 2 * n_cc - n_ester - n_cho_co - n_cn)

    counts[0] = float(n_chn)
    counts[1] = float(n_cc)
    counts[2] = float(n_ar)
    counts[3] = float(n_oh)
    counts[4] = float(n_acoh)
    counts[5] = float(n_ester)
    counts[6] = float(n_cho_co)
    counts[7] = float(n_ether)
    counts[9] = float(n_n_ar)
    counts[10] = float(n_cn)
    counts[11] = float(n_s)
    return counts


class UNIFACActivityModel:
    """Computes vector of UNIFAC activity coefficients gamma_i(x, T) for a mixture."""

    def __init__(self, smiles_list: List[str], temp_k: float = 298.15):
        self.n_comp = len(smiles_list)
        self.temp_k = float(temp_k)
        self.nu = np.stack([decompose_unifac_groups(s) for s in smiles_list], axis=0)  # (N, G)
        self.r_i = self.nu @ _R_K  # (N,)
        self.q_i = self.nu @ _Q_K  # (N,)
        self.z = 10.0
        self.l_i = (self.z / 2.0) * (self.r_i - self.q_i) - (self.r_i - 1.0)
        self.psi = np.exp(-_A_MN / max(200.0, self.temp_k))  # (G, G)

        # Precompute pure-component reference ln(Gamma_k^{(i)})
        self.ln_gamma_pure = np.zeros((self.n_comp, len(_GROUP_NAMES)), dtype=np.float64)
        for i in range(self.n_comp):
            self.ln_gamma_pure[i] = self._group_activity_log(self.nu[i])

    def update_temperature(self, temp_k: float) -> None:
        """Updates temperature-dependent UNIFAC interaction parameters psi and ln_gamma_pure in place."""
        t_k = max(200.0, float(temp_k))
        if abs(t_k - self.temp_k) < 1e-6:
            return
        self.temp_k = t_k
        self.psi = np.exp(-_A_MN / self.temp_k)
        for i in range(self.n_comp):
            self.ln_gamma_pure[i] = self._group_activity_log(self.nu[i])

    def _group_activity_log(self, group_counts: np.ndarray) -> np.ndarray:
        tot_g = float(np.sum(group_counts))
        if tot_g <= 1e-12:
            return np.zeros(len(_GROUP_NAMES), dtype=np.float64)
        X_m = group_counts / tot_g
        denom = float(np.dot(X_m, _Q_K)) + 1e-12
        theta_m = (X_m * _Q_K) / denom  # (G,)
        theta_psi = theta_m @ self.psi    # (G,) sum_m theta_m * Psi_mk
        # sum_m (theta_m * Psi_km) / (sum_n theta_n * Psi_nm)
        term2 = self.psi @ (theta_m / (theta_psi + 1e-12))
        ln_Gamma = _Q_K * (1.0 - np.log(theta_psi + 1e-12) - term2)
        return ln_Gamma

    def compute_gammas(self, mole_fractions: np.ndarray) -> np.ndarray:
        """Returns activity coefficient array gamma_i in [0.25, 10.0] for each component i."""
        if self.n_comp <= 1:
            return np.ones(self.n_comp, dtype=np.float64)

        x = np.maximum(0.0, np.asarray(mole_fractions, dtype=np.float64))
        x_sum = float(np.sum(x))
        if x_sum <= 1e-12:
            return np.ones(self.n_comp, dtype=np.float64)
        x = x / x_sum

        # 1. Combinatorial term
        xr_sum = float(np.dot(x, self.r_i)) + 1e-12
        xq_sum = float(np.dot(x, self.q_i)) + 1e-12
        xl_sum = float(np.dot(x, self.l_i))

        phi_over_x = self.r_i / xr_sum
        theta_over_x = self.q_i / xq_sum
        theta_over_phi = theta_over_x / (phi_over_x + 1e-12)

        ln_gamma_c = (
            np.log(phi_over_x + 1e-12)
            + (self.z / 2.0) * self.q_i * np.log(theta_over_phi + 1e-12)
            + self.l_i
            - phi_over_x * xl_sum
        )

        # 2. Residual term
        mix_counts = x @ self.nu  # (G,)
        ln_Gamma_mix = self._group_activity_log(mix_counts)
        ln_gamma_r = np.sum(self.nu * (ln_Gamma_mix[None, :] - self.ln_gamma_pure), axis=1)

        gamma = np.exp(np.clip(ln_gamma_c + ln_gamma_r, -1.39, 2.31))
        return np.clip(gamma, 0.25, 10.0)
