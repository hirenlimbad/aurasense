"""
Stage 3 User Semantic Engine:
Decouples objective nature behavior Z(t) in R^64 from subjective human word labels.

Implements:
  1. Frozen Stage 1 + Stage 2 Biological Delivery Engine:
     - Pure coordinate-free 64-D manifold state Z_formula(t) in R^64
  2. Few-Shot Contrastive Prototype Tagger:
     - Arbitrary user-defined vocabularies from 3-5 reference exemplars
     - Zero retraining of the backbone
  3. Individual Genetic Sensitivity Vector:
     - w_user in R^64 modeling personal receptor variation & specific anosmia
  4. Split Conformal Calibration:
     - Error rate alpha = 0.10 (90% coverage guarantee)
     - Non-conformity score: s_i = 1 - cos(w_user * Z(t), c_tag)
  5. Sub-millisecond personalized inference (< 1 ms latency)
"""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# Path setup
STAGE3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE3_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"
STAGE2_DIR = PROJECT_ROOT / "v3_stage2"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage1.physics.escape_ode import normalize_temp_profile
from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage2.models.structural_encoder import MolecularStructuralFeaturizer
from v3_stage2.train_stage2 import Stage2System
from v3_stage3.models.odour_thresholds import compute_tag_perceptual_intensity, get_odor_detection_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("UserSemanticEngine")


@dataclass
class TagPredictionResult:
    """Prediction outcome for a single custom odor tag under conformal calibration & psychophysics."""
    tag_name: str
    similarity: float              # Cosine similarity in [-1, 1]
    non_conformity: float          # Standardized margin non-conformity s = -z_score
    conformal_threshold: float     # Conformal quantile q_hat
    conformal_p_value: float       # Empirical p-value
    is_active: bool                # Whether tag is inside the 1-alpha prediction set
    z_score: float = 0.0           # Standardized margin z-score against isotropic background
    description: str = ""
    perceived_intensity_pct: int = 0
    is_faded: bool = False
    status_label: str = "INACTIVE"
    max_oav: float = 0.0
    active_constituents: List[str] = field(default_factory=list)
    sub_threshold_constituents: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag_name": self.tag_name,
            "similarity": round(float(self.similarity), 4),
            "non_conformity": round(float(self.non_conformity), 4),
            "conformal_threshold": round(float(self.conformal_threshold), 4),
            "conformal_p_value": round(float(self.conformal_p_value), 4),
            "z_score": round(float(self.z_score), 4),
            "is_active": bool(self.is_active and not self.is_faded),
            "is_conformal_active": bool(self.is_active),
            "is_faded": bool(self.is_faded),
            "status_label": self.status_label,
            "perceived_intensity_pct": int(self.perceived_intensity_pct),
            "max_oav": round(float(self.max_oav), 2),
            "active_constituents": self.active_constituents,
            "sub_threshold_constituents": self.sub_threshold_constituents,
            "description": self.description
        }


@dataclass
class TagPrototype:
    """Few-Shot Contrastive Tag Prototype with Split Conformal Calibration & Odor Thresholds."""
    tag_name: str
    centroid: torch.Tensor          # (64,) unit-normalized embedding
    calibration_scores: np.ndarray  # Sorted calibration non-conformity scores (s = -z_score)
    q_hat: float                    # (1 - alpha) quantile threshold
    alpha: float = 0.10             # Target coverage error rate (0.10 -> 90% coverage)
    mu_bg: float = 0.0              # Background mean cosine similarity
    sigma_bg: float = 0.125         # Background cosine standard deviation (1/sqrt(64))
    min_z_score: float = 0.65       # Significance guard relaxed for multi-component blends (z >= 0.65, sim >= 0.08)
    raw_pos_centroid: Optional[torch.Tensor] = None
    exemplar_embeddings: Optional[torch.Tensor] = None
    description: str = ""
    exemplar_names: List[str] = field(default_factory=list)

    def evaluate(
        self,
        z_user_norm: torch.Tensor,
        alpha: Optional[float] = None,
        physical_states: Optional[Dict[str, Dict[str, Any]]] = None,
        use_empirical_odt_table: bool = True,
        use_non_odorant_rules: bool = True,
    ) -> TagPredictionResult:
        """
        Evaluates a user-modulated sensory manifold state against this prototype.
        Computes standardized z-score against background reference distribution:
          z_score = (cos(z, c) - mu_bg) / sigma_bg
          s_test = -z_score
        Tag is conformal active if s_test <= q_thresh AND z_score >= min_z_score (0.65).
        """
        target_alpha = alpha if alpha is not None else self.alpha
        
        # Cosine similarity and standardized margin z-score
        sim = float(torch.dot(z_user_norm, self.centroid).item())
        z_score = (sim - self.mu_bg) / (self.sigma_bg + 1e-6)
        s_test = -z_score

        # Compute empirical conformal p-value
        # p = (1 + sum(s_calib >= s_test)) / (N + 1)
        n_cal = len(self.calibration_scores)
        if n_cal > 0:
            count_greater = int(np.sum(self.calibration_scores >= s_test))
            p_val = (1.0 + count_greater) / (n_cal + 1.0)
            
            # Recalculate q_hat if custom alpha passed
            if alpha is not None and alpha != self.alpha:
                q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - target_alpha)) / n_cal)
                q_thresh = float(np.quantile(self.calibration_scores, q_level, method="higher"))
            else:
                q_thresh = self.q_hat
        else:
            p_val = 1.0 if s_test <= self.q_hat else 0.0
            q_thresh = self.q_hat

        # Conformal set membership requires s_test <= q_thresh AND z_score >= min_z_score (0.65) AND sim > 0
        is_conformal_active = bool((s_test <= q_thresh) and (z_score >= self.min_z_score) and (sim > 0.0))

        # Psychophysical Odour Detection Threshold (ODT) evaluation with Hill saturation
        intensity_info = compute_tag_perceptual_intensity(
            tag_name=self.tag_name,
            cosine_similarity=sim,
            physical_states=physical_states or {},
            exemplar_names=self.exemplar_names,
            conformal_active=is_conformal_active,
            z_score=z_score,
            use_empirical_table=use_empirical_odt_table,
            use_non_odorant_rules=use_non_odorant_rules,
        )

        return TagPredictionResult(
            tag_name=self.tag_name,
            similarity=sim,
            non_conformity=s_test,
            conformal_threshold=q_thresh,
            conformal_p_value=p_val,
            is_active=is_conformal_active,
            z_score=z_score,
            description=self.description,
            perceived_intensity_pct=intensity_info["perceived_intensity_pct"],
            is_faded=intensity_info["is_faded"],
            status_label=intensity_info["status_label"],
            max_oav=intensity_info["max_oav"],
            active_constituents=intensity_info["active_constituents"],
            sub_threshold_constituents=intensity_info["sub_threshold_constituents"]
        )


class UserProfile:
    """
    User-specific olfactory profile containing:
      - w_user in R^64: Per-user receptor sensitivity vector (modeling specific anosmia)
      - custom_tags: Custom user-defined vocabulary prototypes with conformal calibration
    """
    def __init__(
        self,
        user_id: str,
        name: str = "",
        manifold_dim: int = 64,
        receptor_sensitivity: Optional[torch.Tensor] = None
    ):
        self.user_id = user_id
        self.name = name or user_id
        self.manifold_dim = manifold_dim
        
        # Receptor sensitivity vector: defaults to all ones (1.0 = standard human observer)
        if receptor_sensitivity is not None:
            self.receptor_sensitivity = receptor_sensitivity.clone().detach().float()
        else:
            self.receptor_sensitivity = torch.ones(manifold_dim, dtype=torch.float32)

        self.custom_tags: Dict[str, TagPrototype] = {}
        self.demographics: Dict[str, Any] = {}
        self.specific_anosmias: List[Dict[str, Any]] = []
        self.intensity_gain: float = 1.0
        self.family_bias: Dict[str, float] = {}
        self.use_empirical_odt_table: bool = True
        self.use_non_odorant_rules: bool = True

    def apply_receptor_sensitivity(self, z_manifold_norm: torch.Tensor) -> torch.Tensor:
        """
        Applies user genetic receptor modulation:
          z_user = Normalize(w_user * Z(t)) in S^63
        """
        # Element-wise weighting with user sensitivity
        w = self.receptor_sensitivity.to(z_manifold_norm.device)
        z_mod = w * z_manifold_norm
        
        # Avoid zero division if entirely anosmic
        norm = torch.norm(z_mod, p=2, dim=-1, keepdim=True)
        if norm.item() < 1e-8:
            return torch.zeros_like(z_mod)
        return z_mod / norm

    def set_anosmia(
        self,
        tag_name: Optional[str] = None,
        contrast_tag_name: Optional[str] = None,
        dimension_indices: Optional[List[int]] = None,
        k_dims: int = 8,
        attenuation: float = 0.0
    ) -> List[int]:
        """
        Simulates specific anosmia by attenuating sensitive receptor dimensions in R^64.
        If contrast_tag_name is provided, zeroes out the dimensions that distinguish
        the target tag from the contrast tag (preserving orthogonal perception).
        """
        if dimension_indices is not None:
            indices_to_cut = dimension_indices
        elif tag_name is not None and tag_name in self.custom_tags:
            proto = self.custom_tags[tag_name]
            c_target = proto.centroid[:self.manifold_dim]
            if contrast_tag_name is not None and contrast_tag_name in self.custom_tags:
                c_contrast = self.custom_tags[contrast_tag_name].centroid[:self.manifold_dim]
                specificity = c_target / (torch.abs(c_contrast) + 1e-4)
                indices_to_cut = torch.topk(specificity, k=k_dims).indices.tolist()
            else:
                indices_to_cut = torch.topk(torch.abs(c_target), k=k_dims).indices.tolist()
        else:
            indices_to_cut = []

        for idx in indices_to_cut:
            self.receptor_sensitivity[idx] = attenuation

        logger.info(f"User '{self.user_id}' sensitivity modified: dimensions {indices_to_cut} set to {attenuation}.")
        return indices_to_cut

    def reset_sensitivity(self) -> None:
        """Resets receptor sensitivity to standard human observer (all 1.0)."""
        self.receptor_sensitivity = torch.ones(self.manifold_dim, dtype=torch.float32)

    @staticmethod
    def _map_tag_to_v4_coarse(tag_name: str) -> List[str]:
        """Maps canonical 17-category or DREAM/custom tag names to v4 coarse classifier keys."""
        alias_map = {
            "floral (flower)": ["Floral Heart Note", "Rose / Rosy Note"],
            "fruity (fruit)": ["Fruity Fresh Note", "Citrus Top Note"],
            "sweet (bakery/gourmand)": ["Gourmand / Sweet Note", "Tonka / Coumarin Note", "Balsamic / Amber Note"],
            "woody (wood)": ["Woody Base Note", "Earthy / Patchouli Note"],
            "spicy (spices)": ["Spicy Warm Note"],
            "musky (musk/fixative)": ["Musky / Animalic Note"],
            "tonka base note": ["Tonka / Coumarin Note", "Balsamic / Amber Note"],
        }
        return alias_map.get(tag_name.strip().lower(), [tag_name])

    def is_anosmic_to(self, comp_name: str, smiles: str = "", cid: Optional[int] = None) -> bool:
        """Returns True if this observer has a documented specific anosmia to the component."""
        if not self.specific_anosmias:
            return False
        cn_low = comp_name.strip().lower()
        smi_low = smiles.strip()
        for entry in self.specific_anosmias:
            if not isinstance(entry, dict):
                continue
            subj_int = entry.get("subject_intensity", None)
            if subj_int is not None and float(subj_int) > 10.0:
                continue
            m_name = str(entry.get("molecule_name", "")).strip().lower()
            e_smi = str(entry.get("smiles", "")).strip()
            e_cid = entry.get("cid", None)
            if cid is not None and e_cid is not None and int(cid) == int(e_cid):
                return True
            if smi_low and e_smi and smi_low == e_smi:
                return True
            if m_name and cn_low and (m_name == cn_low or m_name in cn_low or cn_low in m_name):
                return True
        return False

    def register_tag(
        self,
        tag_name: str,
        centroid: torch.Tensor,
        calibration_scores: np.ndarray,
        q_hat: float,
        alpha: float = 0.10,
        mu_bg: float = 0.0,
        sigma_bg: float = 0.125,
        min_z_score: float = 0.80,
        raw_pos_centroid: Optional[torch.Tensor] = None,
        exemplar_embeddings: Optional[torch.Tensor] = None,
        description: str = "",
        exemplar_names: Optional[List[str]] = None
    ) -> TagPrototype:
        """Stores a calibrated tag prototype in the user's dictionary."""
        proto = TagPrototype(
            tag_name=tag_name,
            centroid=centroid,
            calibration_scores=calibration_scores,
            q_hat=float(q_hat),
            alpha=alpha,
            mu_bg=mu_bg,
            sigma_bg=sigma_bg,
            min_z_score=float(min_z_score),
            raw_pos_centroid=raw_pos_centroid if raw_pos_centroid is not None else centroid.clone(),
            exemplar_embeddings=exemplar_embeddings,
            description=description,
            exemplar_names=exemplar_names or []
        )
        self.custom_tags[tag_name] = proto
        return proto

    def decorrelate_prototypes(self) -> None:
        """
        Retained for API compatibility.
        Contrastive separation is handled natively by the unified Stage 2 semantic space
        and empirical background calibration without destructive subtraction across overlapping tags.
        """
        return

    def predict_tags(
        self,
        z_manifold_norm: torch.Tensor,
        alpha: float = 0.10,
        physical_states: Optional[Dict[str, Dict[str, Any]]] = None,
        autoxidation_pct: Optional[float] = None,
        v4_comp_sem: Optional[Dict[str, Any]] = None,
        occupancy_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Fast zero-training personalized inference (< 1 ms):
        Modulates sensory state by user sensitivity w_user, maps to unified perceptual readout
        if prototypes use fused dimensions, and evaluates calibrated conformal + ODT gates.
        """
        t0 = time.perf_counter()
        z_user_64 = self.apply_receptor_sensitivity(z_manifold_norm)

        # Apply observer-specific anosmia attenuation to physical states & occupancy weights
        eff_physical_states = physical_states
        eff_occupancy_weights = occupancy_weights
        if physical_states and self.specific_anosmias:
            eff_physical_states = {}
            anosmic_comps = set()
            for cname, cdata in physical_states.items():
                cdata_copy = dict(cdata)
                if self.is_anosmic_to(cname, smiles=str(cdata.get("smiles", "")), cid=cdata.get("cid")):
                    cdata_copy["mucus_log10_c"] = -12.0
                    anosmic_comps.add(cname)
                eff_physical_states[cname] = cdata_copy
            if anosmic_comps and occupancy_weights:
                rem_w = {k: (0.0 if k in anosmic_comps else float(v)) for k, v in occupancy_weights.items()}
                w_sum = sum(rem_w.values())
                eff_occupancy_weights = (
                    {k: v / w_sum for k, v in rem_w.items()} if w_sum > 1e-8 else rem_w
                )

        # Compute unified perceptual readout vector on demand when any prototype expects >64 dims
        z_user_fused: Optional[torch.Tensor] = None
        readout_fn = getattr(self, "perceptual_transform", None)

        active_tags: List[TagPredictionResult] = []
        all_results: List[TagPredictionResult] = []

        for tag_name, proto in self.custom_tags.items():
            c_dim = proto.centroid.numel()
            if c_dim == z_user_64.numel():
                z_eval = z_user_64
            else:
                if z_user_fused is None:
                    z_user_fused = readout_fn(z_user_64) if readout_fn is not None else z_user_64
                z_eval = z_user_fused if z_user_fused.numel() == c_dim else z_user_64[:c_dim]

            res = proto.evaluate(
                z_eval,
                alpha=alpha,
                physical_states=eff_physical_states,
                use_empirical_odt_table=self.use_empirical_odt_table,
                use_non_odorant_rules=self.use_non_odorant_rules,
            )

            # Pillar 2 + Pillar 4 unification: blend sharpened v4 coarse support into tag confidence & activation
            if v4_comp_sem and eff_occupancy_weights and "oxid" not in res.tag_name.lower():
                v4_support = 0.0
                has_native_v4_tag = False
                mapped_v4_tags = self._map_tag_to_v4_coarse(res.tag_name)
                for cname, w_occ in eff_occupancy_weights.items():
                    mol_coarse = v4_comp_sem.get(cname, {}).get("coarse", {})
                    if res.tag_name in mol_coarse or any(vt in mol_coarse for vt in mapped_v4_tags):
                        has_native_v4_tag = True
                    p_v4 = max((float(mol_coarse.get(vt, 0.0)) for vt in mapped_v4_tags), default=0.0)
                    p_mol_peak = max((float(v) for v in mol_coarse.values()), default=1.0)
                    spec_floor = max(0.60, 0.84 * p_mol_peak)
                    if p_v4 >= spec_floor:
                        rel_spec = (p_v4 / max(p_mol_peak, 1e-6)) ** 2
                        v4_support += float(w_occ) * p_v4 * rel_spec
                if v4_support >= 0.20 and not res.is_faded:
                    res.is_active = True
                    res.status_label = "ACTIVE"
                    res.conformal_p_value = max(float(res.conformal_p_value), min(0.99, v4_support))
                elif has_native_v4_tag and res.is_active and not res.is_faded and v4_support < 0.08 and res.z_score < 2.60:
                    # Prune false-positive conformal bleed only on native 16-category perfumer tags calibrated with v4
                    res.is_active = False
                    res.status_label = "INACTIVE"

            # Task 1: Autoxidation Prerequisite Gate for "Oxidized Byproduct"
            # Require autoxidation_pct >= 5.0% for tag to be active in 90% conformal set
            if "oxid" in res.tag_name.lower():
                if autoxidation_pct is not None and autoxidation_pct < 5.0:
                    res.is_active = False
                    res.status_label = "INACTIVE"

            all_results.append(res)
            if res.is_active and not res.is_faded:
                active_tags.append(res)

        # Biophysical Audibility Guardrail:
        # If the formula's mucosal concentration is clearly audible (max_oav >= 5.0)
        # and active_tags would otherwise be empty [], promote the #1 highest z_score
        # non-faded tag so a strong perfume never reports "no smell detected".
        formula_max_oav = 0.0
        if eff_physical_states:
            for c_name, c_data in eff_physical_states.items():
                log_c = c_data.get("mucus_log10_c", -12.0)
                odt = get_odor_detection_threshold(
                    c_name,
                    smiles=c_data.get("smiles", ""),
                    use_empirical_table=self.use_empirical_odt_table,
                    use_non_odorant_rules=self.use_non_odorant_rules,
                )
                c_oav = 10.0 ** (log_c - odt)
                if c_oav > formula_max_oav:
                    formula_max_oav = c_oav
        else:
            formula_max_oav = max((r.max_oav for r in all_results), default=0.0)

        if len(active_tags) == 0 and formula_max_oav >= 5.0:
            # Only promote a positively aligned, non-faded tag (never anti-correlated sim <= 0 or z <= 0)
            non_faded = [
                r for r in all_results
                if not r.is_faded
                and r.similarity > 0.0
                and r.z_score > 0.0
                and not ("oxid" in r.tag_name.lower() and autoxidation_pct is not None and autoxidation_pct < 5.0)
            ]
            if non_faded:
                best_tag = max(non_faded, key=lambda x: (x.z_score, x.similarity))
                best_tag.is_active = True
                best_tag.status_label = "IN 90% SET"
                active_tags.append(best_tag)
                logger.debug(f"[Audibility Guardrail] Promoted '{best_tag.tag_name}' (z={best_tag.z_score:.2f}, max_oav={formula_max_oav:.1f}x ODT) for user '{self.user_id}'")

        # Rank active tags by perceived intensity descending, then similarity
        active_tags.sort(key=lambda x: (x.perceived_intensity_pct, x.similarity), reverse=True)
        all_results.sort(key=lambda x: (not x.is_faded, x.is_active, x.perceived_intensity_pct, x.similarity), reverse=True)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "user_id": self.user_id,
            "user_name": self.name,
            "demographics": self.demographics,
            "specific_anosmias": self.specific_anosmias,
            "latency_ms": round(latency_ms, 4),
            "alpha": alpha,
            "confidence_level": f"{int((1 - alpha) * 100)}%",
            "active_tags": [t.to_dict() for t in active_tags],
            "all_evaluated_tags": [t.to_dict() for t in all_results]
        }

    # Alias for API compatibility
    predict_user_perception = predict_tags


class UserSemanticEngine:
    """
    Master Stage 3 User Semantic Engine:
    Coordinates frozen physical delivery (Stage 1) and biological sensory encoding (Stage 2)
    to power Few-Shot Contrastive Tagging and Split Conformal Verification.
    """
    def __init__(
        self,
        stage1_sim: Optional[Stage1MasterSimulator] = None,
        stage2_checkpoint: Optional[Path] = None,
        device: str = "cpu",
        use_empirical_refs: bool = True,
        use_empirical_odt_table: bool = True,
        use_non_odorant_rules: bool = True,
        use_heuristic_overrides: bool = True,
    ):
        logger.info("Initializing Stage 3 User Semantic Engine...")
        self.device = device
        self.use_empirical_odt_table = use_empirical_odt_table
        self.use_non_odorant_rules = use_non_odorant_rules
        self.use_heuristic_overrides = use_heuristic_overrides

        # 1. Initialize Stage 1 Delivery Simulator
        if stage1_sim is not None:
            self.sim = stage1_sim
        else:
            self.sim = Stage1MasterSimulator(use_empirical_refs=use_empirical_refs)

        # 2. Structural Featurizer
        self.featurizer = MolecularStructuralFeaturizer()

        # 3. Load Frozen Stage 2 Biological Backbone
        ckpt_path = stage2_checkpoint or (STAGE2_DIR / "models" / "best_sensory_manifold.pt")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Stage 2 production checkpoint not found at: {ckpt_path}")

        logger.info(f"Loading Stage 2 Frozen Backbone from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
        self.stage2_model = Stage2System(
            raw_dim=729,
            struct_dim=128,
            phys_dim=9,
            hidden_dim=128,
            manifold_dim=64,
            num_m2or_receptors=int(ckpt.get("num_receptors", 64)),
            num_semantic_descriptors=int(ckpt.get("num_semantic_descriptors", 0)),
            use_gnn=bool(ckpt.get("use_gnn", False)),
        ).to(device)

        self.stage2_model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.stage2_model.eval()
        self.semantic_descriptors: List[str] = list(ckpt.get("descriptor_names", []))

        # Freeze all parameters
        for p in self.stage2_model.parameters():
            p.requires_grad = False

        logger.info("Stage 2 model loaded and frozen successfully.")

        # 3b. Load Global ZCA Whitening & Empirical Non-Benchmark Background Parameters
        zca_path = STAGE3_DIR / "data" / "zca_whitening_params.pt"
        if zca_path.exists():
            logger.info(f"Loading Global ZCA Whitening transform from: {zca_path}")
            zca_data = torch.load(zca_path, map_location=device, weights_only=False)
            self.mu_global = zca_data["mu_global"].to(device)
            self.W_zca = zca_data["W_zca"].to(device)
            self.bg_mean_64 = zca_data.get("bg_mean_64", torch.zeros(64)).cpu().float()
            self.bg_cov_64 = zca_data.get("bg_cov_64", (1.0 / 64.0) * torch.eye(64)).cpu().float()
            self.bg_bank_64 = zca_data.get("bg_bank_64", None)
            if self.bg_bank_64 is not None:
                self.bg_bank_64 = self.bg_bank_64.cpu().float()

            self.W_zw_to_sem = zca_data.get("W_zw_to_sem", None)
            if self.W_zw_to_sem is not None:
                self.W_zw_to_sem = self.W_zw_to_sem.cpu().float()
            self.bg_mean_fused = zca_data.get("bg_mean_fused", self.bg_mean_64).cpu().float()
            self.bg_cov_fused = zca_data.get("bg_cov_fused", self.bg_cov_64).cpu().float()
            self.bg_bank_fused = zca_data.get("bg_bank_fused", self.bg_bank_64)
            if self.bg_bank_fused is not None:
                self.bg_bank_fused = self.bg_bank_fused.cpu().float()
        else:
            logger.warning(f"ZCA parameters not found at {zca_path}. Using identity.")
            self.mu_global = torch.zeros(1, 64, device=device)
            self.W_zca = torch.eye(64, device=device)
            self.bg_mean_64 = torch.zeros(64)
            self.bg_cov_64 = (1.0 / 64.0) * torch.eye(64)
            self.bg_bank_64 = None
            self.W_zw_to_sem = None
            self.bg_mean_fused = self.bg_mean_64
            self.bg_cov_fused = self.bg_cov_64
            self.bg_bank_fused = None

        # 3c. Load Hierarchical Conformal Prototypes (16 Coarse + Fine-Grained)
        hier_path = STAGE3_DIR / "data" / "hierarchical_conformal_prototypes.pt"
        self.coarse_prototypes: Dict[str, Dict[str, Any]] = {}
        self.fine_prototypes: Dict[str, Dict[str, Any]] = {}
        self.hierarchical_prototypes: Dict[str, Dict[str, Any]] = {}
        if hier_path.exists():
            hier_data = torch.load(hier_path, map_location="cpu", weights_only=False)
            self.coarse_prototypes = dict(hier_data.get("coarse_prototypes", {}))
            self.fine_prototypes = dict(hier_data.get("fine_prototypes", {}))
            self.hierarchical_prototypes.update(self.coarse_prototypes)
            self.hierarchical_prototypes.update(self.fine_prototypes)
            logger.info(
                f"Loaded {len(self.coarse_prototypes)} coarse + {len(self.fine_prototypes)} fine "
                f"hierarchical conformal prototypes from {hier_path}"
            )
        else:
            logger.warning(f"Hierarchical prototypes not found at {hier_path}.")

        # 3d. Load Pillar 2 v4 Expanded Perfumery Semantic Classifier (4,842 molecules)
        v4_clf_path = STAGE3_DIR / "data" / "v4_semantic_classifier.joblib"
        self.v4_semantic_bundle: Optional[Dict[str, Any]] = None
        self._v4_mol_cache: Dict[str, Dict[str, Any]] = {}
        self._struct_feat_cache: Dict[str, np.ndarray] = {}
        if v4_clf_path.exists():
            import joblib
            self.v4_semantic_bundle = joblib.load(v4_clf_path)
            # Pre-extract ExtraTrees tree_ structures and force n_jobs=1 so 1-row inference
            # never spawns joblib/loky worker pools or runs sklearn wrapper overhead.
            for _grp in ("coarse_models", "malodor_models", "fine_models"):
                for _m in self.v4_semantic_bundle.get(_grp, {}).values():
                    _et = _m.get("et_model")
                    if _et is not None:
                        if hasattr(_et, "n_jobs"):
                            _et.n_jobs = 1
                        if hasattr(_et, "estimators_") and getattr(_et, "n_classes_", 0) == 2:
                            _m["_et_trees"] = [e.tree_ for e in _et.estimators_]
            for _sub in self.v4_semantic_bundle.get("specialist_models", {}).values():
                for _m in _sub.values():
                    _et = _m.get("et_model")
                    if _et is not None and hasattr(_et, "n_jobs"):
                        _et.n_jobs = 1
            n_spec = sum(len(v) for v in self.v4_semantic_bundle.get("specialist_models", {}).values())
            logger.info(
                f"Loaded Pillar 2 v4 semantic classifier ({len(self.v4_semantic_bundle['coarse_models'])} coarse, "
                f"{len(self.v4_semantic_bundle['fine_models'])} fine descriptors, {n_spec} specialist sub-notes) from {v4_clf_path}"
            )

        # 3e. Load Fitted Mixture Psychophysics Parameters (Snitz 2013 & Ravia 2020)
        mix_psy_path = STAGE3_DIR / "data" / "mixture_psychophysics_params.json"
        self.mixture_psychophysics: Dict[str, float] = {
            "stevens_base": 0.68,
            "stevens_steric": 0.18,
            "s_half_base": 1200.0,
            "mask_base": 0.55,
            "mask_cos": 0.45,
            "mask_floor": 0.25,
            "w_mix": 0.25,
        }
        if mix_psy_path.exists():
            import json
            loaded_mp = json.loads(mix_psy_path.read_text())
            for k in list(self.mixture_psychophysics.keys()):
                if k in loaded_mp:
                    self.mixture_psychophysics[k] = float(loaded_mp[k])
            logger.info(f"Loaded fitted mixture psychophysics from {mix_psy_path}: {self.mixture_psychophysics}")

        # 4. User Registry
        self.users: Dict[str, UserProfile] = {}

    def whiten_vector(self, z: torch.Tensor) -> torch.Tensor:
        """Applies global ZCA whitening: Z_w = Normalize((Z - mu_global) @ W_zca) on S^63."""
        is_1d = (z.dim() == 1)
        z_2d = z.view(-1, 64).to(self.device)
        z_w = (z_2d - self.mu_global) @ self.W_zca
        z_norm = F.normalize(z_w, p=2, dim=-1)
        return z_norm.squeeze(0) if is_1d else z_norm

    def perceptual_readout(self, z_64: torch.Tensor) -> torch.Tensor:
        """
        Maps a 64-D whitened / user-modulated receptor vector into the unified Stage 3
        perceptual readout space [z_64 || Normalize(z_64 @ W_zw_to_sem)] without losing
        receptor-level anosmia sensitivity w_user in R^64.
        """
        if self.W_zw_to_sem is None:
            return z_64
        is_1d = (z_64.dim() == 1)
        z2 = z_64.view(-1, 64).cpu().float()
        sem_proj = F.normalize(z2 @ self.W_zw_to_sem, p=2, dim=-1)
        fused = F.normalize(torch.cat([z2, sem_proj], dim=-1), p=2, dim=-1)
        return fused.squeeze(0) if is_1d else fused

    def predict_learned_semantics(self, z_raw_64: torch.Tensor, top_k: int = 12) -> List[Dict[str, Any]]:
        """Exposes Stage 2's trained 113-descriptor semantic head probabilities directly on raw Z(t)."""
        if not self.semantic_descriptors:
            return []
        z_2d = z_raw_64.view(-1, 64).to(self.device)
        with torch.no_grad():
            logits = self.stage2_model.sensory_manifold.compute_semantic_logits(z_2d)
            if logits is None:
                return []
            probs = torch.sigmoid(logits)[0].cpu()
        k = min(top_k, probs.numel())
        vals, idxs = torch.topk(probs, k=k)
        return [
            {"descriptor": self.semantic_descriptors[int(i)], "probability": round(float(v), 4)}
            for v, i in zip(vals, idxs)
        ]

    def get_or_create_user(
        self,
        user_id: str,
        name: str = "",
        receptor_sensitivity: Optional[torch.Tensor] = None
    ) -> UserProfile:
        """Retrieves or registers a new user profile wired to the engine's perceptual readout."""
        if user_id not in self.users:
            profile = UserProfile(
                user_id=user_id,
                name=name,
                manifold_dim=64,
                receptor_sensitivity=receptor_sensitivity
            )
            profile.perceptual_transform = self.perceptual_readout
            profile.use_empirical_odt_table = self.use_empirical_odt_table
            profile.use_non_odorant_rules = self.use_non_odorant_rules
            self.users[user_id] = profile
        return self.users[user_id]

    def load_real_observers(self, pt_path: Optional[Path] = None) -> List[str]:
        """
        Loads the real empirical human observers curated from the
        Rockefeller / DREAM Olfaction Challenge (Keller et al., Science 2017).
        """
        data_path = pt_path or (STAGE3_DIR / "data" / "dream_real_observers.pt")
        if not data_path.exists():
            logger.warning(f"Real observer dataset not found at: {data_path}")
            return []

        data = torch.load(data_path, weights_only=False, map_location="cpu")
        loaded_ids = []

        for obs_id, obs_info in data.items():
            r_sens = obs_info.get("receptor_sensitivity", None)
            user = self.get_or_create_user(
                user_id=obs_id,
                name=obs_info["display_name"],
                receptor_sensitivity=r_sens,
            )
            if r_sens is not None:
                user.receptor_sensitivity = r_sens.clone().detach().float()
            user.intensity_gain = float(obs_info.get("intensity_gain", 1.0))
            user.family_bias = dict(obs_info.get("family_bias", {}))
            user.demographics = obs_info.get("demographics", {})
            user.specific_anosmias = obs_info.get("specific_anosmias", [])

            # Register each empirical tag prototype
            for tag_name, tinfo in obs_info["tags"].items():
                raw_q = float(tinfo["q_hat"])
                ex_names = [e["name"] for e in tinfo.get("exemplars", []) if isinstance(e, dict) and "name" in e]
                proto = TagPrototype(
                    tag_name=tag_name,
                    centroid=tinfo["centroid"].float(),
                    calibration_scores=np.array(tinfo["calibration_scores"], dtype=np.float32),
                    q_hat=raw_q,
                    alpha=0.10,
                    mu_bg=float(tinfo.get("mu_bg", 0.0)),
                    sigma_bg=float(tinfo.get("sigma_bg", 0.125)),
                    min_z_score=float(tinfo.get("min_z_score", 0.80)),
                    description=f"Empirically derived from {len(tinfo.get('exemplars', []))} DREAM cohort molecules",
                    exemplar_names=ex_names
                )
                user.custom_tags[tag_name] = proto

            loaded_ids.append(obs_id)

        logger.info(f"Loaded {len(loaded_ids)} real empirical DREAM observers into UserSemanticEngine.")
        return loaded_ids

    def encode_single_molecule(
        self,
        smiles: str,
        log10_c_mucus: float = -4.0,
        m_ox: float = 0.0
    ) -> torch.Tensor:
        """
        Encodes a single molecule into normalized 64-D sensory manifold state Z(t) in S^63,
        whitened via global ZCA transform.
        """
        raw_struct = torch.from_numpy(self.featurizer.featurize_smiles(smiles)).unsqueeze(0).to(self.device)
        props = self.sim.featurize_single_molecule(smiles)
        
        b_vec = torch.tensor([[
            float(log10_c_mucus),
            float(log10_c_mucus),
            1.0,
            float(props["dft_gap_ev"]),
            float(props["xtb_homo_ev"]),
            float(props["xtb_dipole_debye"]),
            float(props["abraham_a"] + props["abraham_b"]),
            float(props["log_koa"]),
            float(m_ox)
        ]], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            out = self.stage2_model.encode_single_odorant(raw_struct, b_vec, smiles=[smiles])
        z_raw = out["z_manifold_norm"][0]
        return self.whiten_vector(z_raw).cpu()

    def encode_single_molecule_readout(
        self,
        smiles: str,
        log10_c_mucus: float = -4.0,
        m_ox: float = 0.0
    ) -> torch.Tensor:
        """
        Extracts the balanced 105-D multi-scale representation on S^104:
            [ Z(t) in R^64 || alpha * b_i in R^9 || beta * h_pca in R^32 ]
        Preserves mixture biophysics while maximizing single-molecule dictionary accuracy.
        """
        if not hasattr(self, "_residual_wrapper") or self._residual_wrapper is None:
            from v3_stage3.models.residual_readout import ResidualReadoutWrapper
            self._residual_wrapper = ResidualReadoutWrapper(engine=self)

        z = self.encode_single_molecule(smiles, log10_c_mucus=log10_c_mucus, m_ox=m_ox)
        f105 = self._residual_wrapper.encode_readout_vector(
            smiles,
            z_manifold=z.numpy(),
            log10_c_mucus=log10_c_mucus,
            m_ox=m_ox
        )
        return torch.from_numpy(f105).float()

    @staticmethod
    def _mlp_coarse_logits(w: Dict[str, Any], x_scaled_1d: np.ndarray, return_fine: bool = False):
        def ln(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
            mu = x.mean()
            var = x.var()
            return ((x - mu) / np.sqrt(var + 1e-5)) * gamma + beta

        def gelu(x: np.ndarray) -> np.ndarray:
            return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

        h0 = gelu(ln(w["fc1_w"] @ x_scaled_1d + w["fc1_b"], w["ln1_w"], w["ln1_b"]))
        if "fc_res_w" in w:
            h1 = h0 + gelu(ln(w["fc_res_w"] @ h0 + w["fc_res_b"], w["ln_res_w"], w["ln_res_b"]))
        else:
            h1 = h0
        h2 = gelu(ln(w["fc2_w"] @ h1 + w["fc2_b"], w["ln2_w"], w["ln2_b"]))
        lc = w["head_c_w"] @ h2 + w["head_c_b"]
        if return_fine and "head_f_w" in w:
            return lc, w["head_f_w"] @ h2 + w["head_f_b"]
        return lc

    def _predict_v4_molecule_semantics(self, smiles: str, z_white: torch.Tensor) -> Dict[str, Any]:
        """
        Pillar 2 (v4/v5/v6 Ensemble): Predicts calibrated coarse (16 families), fine (120 descriptors),
        and malodor off-note probabilities using LR + HistGradientBoosting + ExtraTrees + Multi-Task Residual MLP.
        """
        if self.v4_semantic_bundle is None or not smiles:
            return {"coarse": {}, "fine": {}, "malodor": {}, "is_indolic": False}
        if smiles in self._v4_mol_cache:
            return self._v4_mol_cache[smiles]

        try:
            from rdkit import Chem
            from v3_stage3.models.semantic_features import featurize_semantic_extra
            from v3_stage3.models.train_odt_predictor import featurize_odt_smiles
            f_rd = featurize_odt_smiles(smiles, phys_props=None)
            if f_rd is None:
                return {"coarse": {}, "fine": {}, "malodor": {}, "is_indolic": False}
            z_np = z_white.detach().cpu().numpy().reshape(-1)
            mtype = self.v4_semantic_bundle.get("model_type", "linear")
            feat_dim = int(self.v4_semantic_bundle.get("metadata", {}).get("feature_dim", 354))
            if feat_dim > 400:
                f_ext = featurize_semantic_extra(smiles)
                if f_ext is None:
                    return {"coarse": {}, "fine": {}, "malodor": {}, "is_indolic": False, "mw": 0.0, "is_macrocyclic": False}
                x_raw = np.concatenate([z_np, f_rd, f_ext])
            else:
                x_raw = np.concatenate([z_np, f_rd])
            x_raw_2d = x_raw.reshape(1, -1)
            x_raw_2d_f32 = x_raw_2d.astype(np.float32)
            x = (x_raw - self.v4_semantic_bundle["scaler_mean"]) / (self.v4_semantic_bundle["scaler_scale"] + 1e-8)

            is_v6 = mtype == "ensemble_v6"
            is_v5 = mtype == "ensemble_v5"
            mlp_logits = None
            mlp_fine_logits = None
            if is_v6 and "mlp_bag_weights" in self.v4_semantic_bundle:
                bags = [self._mlp_coarse_logits(w, x, return_fine=True) for w in self.v4_semantic_bundle["mlp_bag_weights"]]
                mlp_logits = np.mean([b[0] for b in bags], axis=0)
                mlp_fine_logits = np.mean([b[1] for b in bags], axis=0)
            elif is_v5 and "mlp_weights" in self.v4_semantic_bundle:
                mlp_logits = self._mlp_coarse_logits(self.v4_semantic_bundle["mlp_weights"], x)

            def _eval_entry(m: Dict[str, Any]) -> float:
                lr_logit = float(np.dot(x, m["coef"]) + m["intercept"])
                if is_v6 and "hgb_model" in m and "et_model" in m:
                    hgb_p = float(np.clip(m["hgb_model"].predict_proba(x_raw_2d)[0, 1], 1e-4, 1.0 - 1e-4))
                    hgb_logit = math.log(hgb_p / (1.0 - hgb_p))
                    et_trees = m.get("_et_trees")
                    if et_trees is not None:
                        acc_1 = 0.0
                        for _t in et_trees:
                            _v = _t.predict(x_raw_2d_f32)[0]
                            _s = float(_v[0] + _v[1])
                            if _s > 0.0:
                                acc_1 += float(_v[1]) / _s
                        et_raw = acc_1 / len(et_trees)
                    else:
                        et_raw = float(m["et_model"].predict_proba(x_raw_2d)[0, 1])
                    et_p = 1e-4 if et_raw < 1e-4 else (1.0 - 1e-4 if et_raw > 1.0 - 1e-4 else et_raw)
                    et_logit = math.log(et_p / (1.0 - et_p))
                    w_ens = m.get("ensemble_weights", (0.25, 0.25, 0.25, 0.25))
                    zs = m.get("z_stats", [(0.0, 1.0)] * 4)
                    m_idx = m.get("mlp_index")
                    if mlp_logits is not None and m_idx is not None:
                        mlp_l = float(mlp_logits[m_idx])
                        raw_l = (
                            w_ens[0] * ((lr_logit - zs[0][0]) / zs[0][1])
                            + w_ens[1] * ((hgb_logit - zs[1][0]) / zs[1][1])
                            + w_ens[2] * ((et_logit - zs[2][0]) / zs[2][1])
                            + w_ens[3] * ((mlp_l - zs[3][0]) / zs[3][1])
                        )
                    else:
                        raw_l = w_ens[0] * lr_logit + w_ens[1] * hgb_logit + w_ens[2] * et_logit
                    cal_l = float(m.get("cal_a", 1.0)) * raw_l + float(m.get("cal_b", 0.0))
                elif is_v5 and "hgb_model" in m:
                    hgb_p = float(np.clip(m["hgb_model"].predict_proba(x_raw_2d)[0, 1], 1e-4, 1.0 - 1e-4))
                    hgb_logit = math.log(hgb_p / (1.0 - hgb_p))
                    w_lr, w_hgb, w_mlp = m.get("ensemble_weights", (0.5, 0.5, 0.0))
                    m_idx = m.get("mlp_index")
                    mlp_l = float(mlp_logits[m_idx]) if (mlp_logits is not None and m_idx is not None) else 0.0
                    raw_l = w_lr * lr_logit + w_hgb * hgb_logit + w_mlp * mlp_l
                    cal_l = float(m.get("cal_a", 1.0)) * raw_l + float(m.get("cal_b", 0.0))
                else:
                    cal_l = lr_logit
                return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, cal_l))))

            coarse_probs = {
                cname: _eval_entry(m)
                for cname, m in self.v4_semantic_bundle["coarse_models"].items()
            }
            malodor_probs = {
                mname: _eval_entry(m)
                for mname, m in self.v4_semantic_bundle.get("malodor_models", {}).items()
            }

            fine_probs = {}
            for fname, m in self.v4_semantic_bundle["fine_models"].items():
                logit = float(np.dot(x, m["coef"]) + m["intercept"])
                f_idx = m.get("mlp_fine_index")
                if mlp_fine_logits is not None and f_idx is not None:
                    logit = 0.60 * logit + 0.40 * float(mlp_fine_logits[f_idx])
                p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                if p >= 0.55:
                    fine_probs[fname] = {
                        "prob": p,
                        "coarse_parents": m.get("coarse_parents", []),
                    }

            # Lazy-evaluate Step 2 Conditional Specialist Sub-Classifiers per (molecule, coarse_family) on demand
            z_norm_64 = (z_np / (np.linalg.norm(z_np) + 1e-8)).astype(np.float32)

            from rdkit.Chem import Descriptors
            mol = Chem.MolFromSmiles(smiles)
            ind_pat = Chem.MolFromSmarts("c1ccc2[nH]ccc2c1")
            is_indolic = bool(mol is not None and ind_pat is not None and mol.HasSubstructMatch(ind_pat))
            mol_mw = float(Descriptors.MolWt(mol)) if mol is not None else 0.0
            is_macrocyclic = bool(mol is not None and any(len(r) >= 12 for r in mol.GetRingInfo().AtomRings()))

            res = {
                "coarse": coarse_probs,
                "fine": fine_probs,
                "specialists": {},
                "_x_scaled": x.astype(np.float32),
                "_x_raw_2d": x_raw_2d,
                "_z_norm_64": z_norm_64,
                "malodor": malodor_probs,
                "is_indolic": is_indolic,
                "mw": mol_mw,
                "is_macrocyclic": is_macrocyclic,
            }
            self._v4_mol_cache[smiles] = res
            return res
        except Exception:
            return {"coarse": {}, "fine": {}, "specialists": {}, "malodor": {}, "is_indolic": False, "mw": 0.0, "is_macrocyclic": False}

    def _predict_v4_molecule_semantics_batch(self, items: List[Tuple[str, torch.Tensor]]) -> None:
        """
        Batched version of _predict_v4_molecule_semantics for K uncached molecules.
        Evaluates HGB and ExtraTrees on (K, D) in a single call per model for identical outputs.
        """
        if self.v4_semantic_bundle is None:
            return
        pending: List[Tuple[str, torch.Tensor]] = []
        seen = set()
        for smi, z_w in items:
            if smi and smi not in self._v4_mol_cache and smi not in seen:
                seen.add(smi)
                pending.append((smi, z_w))
        if len(pending) <= 1:
            for smi, z_w in pending:
                self._predict_v4_molecule_semantics(smi, z_w)
            return

        try:
            from concurrent.futures import ThreadPoolExecutor
            from rdkit import Chem
            from rdkit.Chem import Descriptors
            from v3_stage3.models.semantic_features import featurize_semantic_extra
            from v3_stage3.models.train_odt_predictor import featurize_odt_smiles

            feat_dim = int(self.v4_semantic_bundle.get("metadata", {}).get("feature_dim", 354))
            need_extra = feat_dim > 400

            def _featurize_one(smi: str):
                f_rd = featurize_odt_smiles(smi, phys_props=None)
                if f_rd is None:
                    return None
                f_ext = featurize_semantic_extra(smi) if need_extra else None
                if need_extra and f_ext is None:
                    return None
                return (f_rd, f_ext)

            with ThreadPoolExecutor(max_workers=min(4, len(pending))) as ex:
                feats = list(ex.map(_featurize_one, [s for s, _ in pending]))

            valid_items = []
            x_raw_rows = []
            z_nps = []
            for (smi, z_w), ft in zip(pending, feats):
                if ft is None:
                    continue
                f_rd, f_ext = ft
                z_np = z_w.detach().cpu().numpy().reshape(-1)
                x_raw = np.concatenate([z_np, f_rd, f_ext]) if need_extra else np.concatenate([z_np, f_rd])
                valid_items.append(smi)
                x_raw_rows.append(x_raw)
                z_nps.append(z_np)

            if not valid_items:
                return

            K = len(valid_items)
            X_raw = np.stack(x_raw_rows, axis=0)
            X_raw_f32 = X_raw.astype(np.float32)
            X_scaled = (X_raw - self.v4_semantic_bundle["scaler_mean"]) / (self.v4_semantic_bundle["scaler_scale"] + 1e-8)

            mtype = self.v4_semantic_bundle.get("model_type", "linear")
            is_v6 = mtype == "ensemble_v6"
            is_v5 = mtype == "ensemble_v5"

            mlp_logits_list = [None] * K
            mlp_fine_logits_list = [None] * K
            if is_v6 and "mlp_bag_weights" in self.v4_semantic_bundle:
                bag_ws = self.v4_semantic_bundle["mlp_bag_weights"]
                for k_idx in range(K):
                    bags = [self._mlp_coarse_logits(w, X_scaled[k_idx], return_fine=True) for w in bag_ws]
                    mlp_logits_list[k_idx] = np.mean([b[0] for b in bags], axis=0)
                    mlp_fine_logits_list[k_idx] = np.mean([b[1] for b in bags], axis=0)
            elif is_v5 and "mlp_weights" in self.v4_semantic_bundle:
                mw = self.v4_semantic_bundle["mlp_weights"]
                for k_idx in range(K):
                    mlp_logits_list[k_idx] = self._mlp_coarse_logits(mw, X_scaled[k_idx])

            def _eval_group_batch(models_dict: Dict[str, Any]) -> List[Dict[str, float]]:
                per_mol = [{} for _ in range(K)]
                for name, m in models_dict.items():
                    lr_logits = X_scaled @ m["coef"] + m["intercept"]
                    if is_v6 and "hgb_model" in m and "et_model" in m:
                        hgb_ps = np.clip(m["hgb_model"].predict_proba(X_raw)[:, 1], 1e-4, 1.0 - 1e-4)
                        hgb_logits = np.log(hgb_ps / (1.0 - hgb_ps))
                        et_trees = m.get("_et_trees")
                        if et_trees is not None:
                            acc = np.zeros(K, dtype=np.float64)
                            for _t in et_trees:
                                _v = _t.predict(X_raw_f32)
                                _s = _v[:, 0] + _v[:, 1]
                                mask_nz = _s > 0.0
                                acc[mask_nz] += _v[mask_nz, 1] / _s[mask_nz]
                            et_raw = acc / len(et_trees)
                        else:
                            et_raw = m["et_model"].predict_proba(X_raw)[:, 1]
                        et_ps = np.clip(et_raw, 1e-4, 1.0 - 1e-4)
                        et_logits = np.log(et_ps / (1.0 - et_ps))
                        w_ens = m.get("ensemble_weights", (0.25, 0.25, 0.25, 0.25))
                        zs = m.get("z_stats", [(0.0, 1.0)] * 4)
                        m_idx = m.get("mlp_index")
                        cal_a = float(m.get("cal_a", 1.0))
                        cal_b = float(m.get("cal_b", 0.0))
                        for k_idx in range(K):
                            ml = mlp_logits_list[k_idx]
                            if ml is not None and m_idx is not None:
                                raw_l = (
                                    w_ens[0] * ((float(lr_logits[k_idx]) - zs[0][0]) / zs[0][1])
                                    + w_ens[1] * ((float(hgb_logits[k_idx]) - zs[1][0]) / zs[1][1])
                                    + w_ens[2] * ((float(et_logits[k_idx]) - zs[2][0]) / zs[2][1])
                                    + w_ens[3] * ((float(ml[m_idx]) - zs[3][0]) / zs[3][1])
                                )
                            else:
                                raw_l = w_ens[0] * float(lr_logits[k_idx]) + w_ens[1] * float(hgb_logits[k_idx]) + w_ens[2] * float(et_logits[k_idx])
                            cal_l = cal_a * raw_l + cal_b
                            per_mol[k_idx][name] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, cal_l))))
                    elif is_v5 and "hgb_model" in m:
                        hgb_ps = np.clip(m["hgb_model"].predict_proba(X_raw)[:, 1], 1e-4, 1.0 - 1e-4)
                        hgb_logits = np.log(hgb_ps / (1.0 - hgb_ps))
                        w_lr, w_hgb, w_mlp = m.get("ensemble_weights", (0.5, 0.5, 0.0))
                        m_idx = m.get("mlp_index")
                        cal_a = float(m.get("cal_a", 1.0))
                        cal_b = float(m.get("cal_b", 0.0))
                        for k_idx in range(K):
                            ml = mlp_logits_list[k_idx]
                            mlp_l = float(ml[m_idx]) if (ml is not None and m_idx is not None) else 0.0
                            raw_l = w_lr * float(lr_logits[k_idx]) + w_hgb * float(hgb_logits[k_idx]) + w_mlp * mlp_l
                            cal_l = cal_a * raw_l + cal_b
                            per_mol[k_idx][name] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, cal_l))))
                    else:
                        for k_idx in range(K):
                            cal_l = float(lr_logits[k_idx])
                            per_mol[k_idx][name] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, cal_l))))
                return per_mol

            coarse_batch = _eval_group_batch(self.v4_semantic_bundle["coarse_models"])
            malodor_batch = _eval_group_batch(self.v4_semantic_bundle.get("malodor_models", {}))

            fine_batch = [{} for _ in range(K)]
            for fname, m in self.v4_semantic_bundle["fine_models"].items():
                logits = X_scaled @ m["coef"] + m["intercept"]
                f_idx = m.get("mlp_fine_index")
                parents = m.get("coarse_parents", [])
                for k_idx in range(K):
                    logit = float(logits[k_idx])
                    mfl = mlp_fine_logits_list[k_idx]
                    if mfl is not None and f_idx is not None:
                        logit = 0.60 * logit + 0.40 * float(mfl[f_idx])
                    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
                    if p >= 0.55:
                        fine_batch[k_idx][fname] = {"prob": p, "coarse_parents": parents}

            ind_pat = Chem.MolFromSmarts("c1ccc2[nH]ccc2c1")
            for k_idx, smi in enumerate(valid_items):
                z_np = z_nps[k_idx]
                z_norm_64 = (z_np / (np.linalg.norm(z_np) + 1e-8)).astype(np.float32)
                mol = Chem.MolFromSmiles(smi)
                is_indolic = bool(mol is not None and ind_pat is not None and mol.HasSubstructMatch(ind_pat))
                mol_mw = float(Descriptors.MolWt(mol)) if mol is not None else 0.0
                is_macrocyclic = bool(mol is not None and any(len(r) >= 12 for r in mol.GetRingInfo().AtomRings()))
                self._v4_mol_cache[smi] = {
                    "coarse": coarse_batch[k_idx],
                    "fine": fine_batch[k_idx],
                    "specialists": {},
                    "_x_scaled": X_scaled[k_idx].astype(np.float32),
                    "_x_raw_2d": X_raw[k_idx:k_idx+1],
                    "_z_norm_64": z_norm_64,
                    "malodor": malodor_batch[k_idx],
                    "is_indolic": is_indolic,
                    "mw": mol_mw,
                    "is_macrocyclic": is_macrocyclic,
                }
        except Exception:
            for smi, z_w in pending:
                self._predict_v4_molecule_semantics(smi, z_w)

    def _eval_specialist_for_family(self, mol_sem: Dict[str, Any], cname: str) -> Dict[str, float]:
        """Lazily evaluates and caches only the specialist sub-models for coarse family `cname`."""
        specs_cache = mol_sem.setdefault("specialists", {})
        if cname in specs_cache:
            return specs_cache[cname]
        if self.v4_semantic_bundle is None:
            specs_cache[cname] = {}
            return {}
        sub_dict = self.v4_semantic_bundle.get("specialist_models", {}).get(cname, {})
        x = mol_sem.get("_x_scaled")
        x_raw_2d = mol_sem.get("_x_raw_2d")
        z_norm_64 = mol_sem.get("_z_norm_64")
        if not sub_dict or x is None or x_raw_2d is None or z_norm_64 is None:
            specs_cache[cname] = {}
            return {}
        out: Dict[str, float] = {}
        for sname, sm in sub_dict.items():
            lr_s_log = float(np.dot(x, sm["coef"]) + sm["intercept"])
            c64 = sm.get("centroid_64")
            if c64 is not None and np.linalg.norm(c64) > 1e-6:
                cos_z = (float(np.dot(z_norm_64, c64)) - float(sm.get("cos_mu", 0.0))) / max(1e-5, float(sm.get("cos_std", 1.0)))
            else:
                cos_z = 0.0
            hgb_s = sm.get("hgb_model")
            if hgb_s is not None:
                p_h = float(np.clip(hgb_s.predict_proba(x_raw_2d)[0, 1], 1e-4, 1.0 - 1e-4))
                hgb_s_log = math.log(p_h / (1.0 - p_h))
                s_logit = 0.48 * lr_s_log + 0.32 * hgb_s_log + 0.20 * cos_z
            else:
                s_logit = 0.65 * lr_s_log + 0.35 * cos_z
            out[sname] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, s_logit))))
        specs_cache[cname] = out
        return out

    def compute_dynamic_time_grid(
        self,
        formula: List[Tuple[str, float, str]],
        substrate: str = "blotter",
        temp_celsius: Optional[float] = None,
        temp_profile: Optional[Any] = None,
    ) -> Tuple[List[float], float]:
        """
        Determines a fragrance-profile-specific time grid and axis horizon [0, T_max]
        from fast Stage 1 evaporation kinetics and human ODTs.
        """
        if not formula:
            return [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0], 24.0

        schedule = normalize_temp_profile(
            temp_profile=temp_profile,
            temp_celsius=temp_celsius,
            substrate=substrate,
        )
        base_probe_grid = [
            0.0, 0.05, 0.0833, 0.1667, 0.25, 0.3333, 0.5, 0.75, 1.0,
            1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 18.0, 24.0, 36.0, 48.0,
        ]
        crit_probes = [round(float(t), 4) for t in schedule.critical_times_hours() if 0.0 <= t <= 48.0]
        probe_grid = sorted(set(base_probe_grid + crit_probes))
        sim_res = self.sim.simulate_formula(
            formula,
            substrate=substrate,
            time_points_hours=probe_grid,
            temp_celsius=temp_celsius,
            temp_profile=schedule,
        )
        odts = {
            name: get_odor_detection_threshold(
                name,
                smiles=smi,
                use_empirical_table=self.use_empirical_odt_table,
                use_non_odorant_rules=self.use_non_odorant_rules,
            )
            for name, _, smi in formula
        }

        probe_stats: List[Dict[str, Any]] = []
        for t_hr in probe_grid:
            comp_states = sim_res["snapshots"][t_hr]["components"]
            gamma = 0.75
            supp_sum = 0.0
            best_comp = None
            best_oav = -1.0
            for name, _, _ in formula:
                log_c = float(comp_states[name]["mucus_log10_c"])
                oav_i = 10.0 ** (log_c - odts[name])
                if oav_i > 0.0:
                    supp_sum += oav_i ** (1.0 / gamma)
                if oav_i > best_oav:
                    best_oav = oav_i
                    best_comp = name
            oav_eff = supp_sum ** gamma if supp_sum > 0.0 else 0.0
            inten_pct = (math.log10(oav_eff) / 3.5) * 100.0 if oav_eff >= 1.0 else 0.0
            probe_stats.append({
                "t": float(t_hr),
                "oav_eff": float(oav_eff),
                "inten": float(max(0.0, min(100.0, inten_pct))),
                "dom": best_comp if oav_eff >= 1.0 else "__FADED__",
            })

        # 1. Determine dynamic horizon T_max from active persistence & late-drydown rate
        active_probes = [p for p in probe_stats if p["oav_eff"] >= 1.0]
        if not active_probes:
            t_max = 1.0
        else:
            last_active_t = max(p["t"] for p in active_probes)
            fade_probe = next((p for p in probe_stats if p["t"] > 0.0 and p["oav_eff"] < 1.0 and p["t"] > last_active_t), None)
            if fade_probe is not None and fade_probe["t"] <= 20.0:
                t_max = float(fade_probe["t"])
                if t_max < 0.75:
                    t_max = 0.75
            else:
                p8 = next((p for p in probe_stats if abs(p["t"] - 8.0) < 1e-4), None)
                p24 = next((p for p in probe_stats if abs(p["t"] - 24.0) < 1e-4), None)
                p36 = next((p for p in probe_stats if abs(p["t"] - 36.0) < 1e-4), None)
                p48 = next((p for p in probe_stats if abs(p["t"] - 48.0) < 1e-4), None)
                # Extend ultra-tenacious heavy fixative formulas to 36h or 48h when slow-evaporating
                if p24 and p8 and p24["oav_eff"] >= 120.0 and p24["oav_eff"] >= 0.78 * max(1.0, p8["oav_eff"]):
                    if p48 and p48["oav_eff"] >= 90.0:
                        t_max = 48.0
                    elif p36 and p36["oav_eff"] >= 70.0:
                        t_max = 36.0
                    else:
                        t_max = 24.0
                else:
                    t_max = 24.0

        # 2. Select profile-specific timestamps inside [0, t_max] spaced on (t / t_max)^0.45
        in_window = [p for p in probe_stats if p["t"] <= t_max + 1e-6]
        min_norm_gap = 0.075

        def _norm_x(t_val: float) -> float:
            return (max(0.0, t_val) / max(1e-6, t_max)) ** 0.45

        selected: List[float] = [0.0, t_max]

        def _try_add(t_cand: float, min_gap: float = min_norm_gap) -> bool:
            nx = _norm_x(t_cand)
            if all(abs(_norm_x(s) - nx) >= min_gap for s in selected):
                selected.append(round(float(t_cand), 4))
                return True
            return False

        # Priority A: Component dominance shift times & fade onset
        for i in range(1, len(in_window)):
            if in_window[i]["dom"] != in_window[i - 1]["dom"]:
                _try_add(in_window[i]["t"])

        if not schedule.is_constant:
            for t_crit in schedule.critical_times_hours():
                if 0.0 < t_crit < t_max:
                    _try_add(t_crit, min_gap=0.035)

        # Priority B: Sharp perceptual intensity inflections (~20% change steps, falling or thermal bloom rising)
        last_inflect_inten = in_window[0]["inten"]
        for p in in_window[1:-1]:
            if abs(p["inten"] - last_inflect_inten) >= 18.0:
                if _try_add(p["t"]):
                    last_inflect_inten = p["inten"]

        # Priority C: Clean grid fill on uniform (t / t_max)^0.45 quantiles up to 9 points
        cand_pool = [p["t"] for p in in_window if 0.0 < p["t"] < t_max]
        target_count = min(9, max(6, len(in_window)))
        if cand_pool and len(selected) < target_count:
            target_fracs = np.linspace(0.14, 0.88, target_count - 2)
            for frac in target_fracs:
                if len(selected) >= target_count:
                    break
                best_t = min(cand_pool, key=lambda ct: abs(_norm_x(ct) - float(frac)))
                _try_add(best_t)

        # Fallback: relax gap slightly if fewer than 7 points
        if len(selected) < 7:
            for p in in_window:
                nx = _norm_x(p["t"])
                if all(abs(_norm_x(s) - nx) >= 0.04 for s in selected):
                    selected.append(round(float(p["t"]), 4))
                if len(selected) >= 7:
                    break

        selected = sorted(set(selected))
        return selected, float(t_max)

    def encode_formula_trajectory(
        self,
        formula: List[Tuple[str, float, str]],
        time_points_hours: List[float],
        substrate: str = "blotter",
        temp_celsius: Optional[float] = None,
        temp_profile: Optional[Any] = None,
    ) -> Dict[float, Dict[str, Any]]:
        """
        Runs Stage 1 evaporation & autoxidation ODE simulation and Stage 2 competitive pooling
        to generate time-resolved Z_formula(t) across requested time points.
        """
        # Integrate Stage 1 on a canonical causal adaptation grid union requested times
        # so receptor adaptation cum_exposure(t) is invariant to caller-supplied time_points_hours.
        schedule = normalize_temp_profile(
            temp_profile=temp_profile,
            temp_celsius=temp_celsius,
            substrate=substrate,
        )
        max_req_t = max([float(t) for t in time_points_hours], default=0.0)
        canonical_adapt_grid = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0]
        crit_times = [t for t in schedule.critical_times_hours() if 0.0 <= t <= max_req_t]
        sim_times = sorted(set([float(t) for t in time_points_hours] + [t for t in canonical_adapt_grid if t <= max_req_t] + crit_times))
        sim_res = self.sim.simulate_formula(
            formula,
            substrate=substrate,
            time_points_hours=sim_times,
            temp_celsius=temp_celsius,
            temp_profile=schedule,
        )

        comp_smiles = [smi for _, _, smi in formula]
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        comp_mws = []
        raw_structs = []
        for smi in comp_smiles:
            if smi not in self._struct_feat_cache:
                self._struct_feat_cache[smi] = self.featurizer.featurize_smiles(smi)
            raw_structs.append(self._struct_feat_cache[smi])
            mol_mw = Chem.MolFromSmiles(smi)
            comp_mws.append(float(Descriptors.MolWt(mol_mw)) if mol_mw is not None else 180.0)
        comp_mws_arr = np.array(comp_mws, dtype=np.float64)
        comp_steric = 1.0 / (1.0 + np.exp(-(comp_mws_arr - 205.0) / 18.0))

        s_tensor = torch.from_numpy(np.stack(raw_structs, axis=0)).unsqueeze(0).to(self.device)
        mask = torch.ones(1, len(formula), dtype=torch.bool, device=self.device)

        n_f = len(formula)
        comp_odts = [
            get_odor_detection_threshold(
                name,
                smiles=smi,
                use_empirical_table=self.use_empirical_odt_table,
                use_non_odorant_rules=self.use_non_odorant_rules,
            )
            for name, _, smi in formula
        ]
        # Precompute grid-invariant causal receptor adaptation across sim_times
        # Smooth onset ramp (tau_onset=0.25h) + stimulus-gated resensitization decay
        # (deepens under continuous stimulation; recovers exponentially with tau_rec=2.0h when odorant clears)
        tau_onset_hr = 0.25
        tau_rec_hr = 2.0
        cum_exposure_by_t: Dict[float, np.ndarray] = {}
        cum_exposure = np.zeros(n_f, dtype=np.float64)
        prev_t_hr: Optional[float] = None
        prev_stim = np.zeros(n_f, dtype=np.float64)
        for t_sim in sim_times:
            snap_s = sim_res["snapshots"][t_sim]
            oav_s = [
                10.0 ** (float(snap_s["components"][name]["mucus_log10_c"]) - comp_odts[idx])
                for idx, (name, _, _) in enumerate(formula)
            ]
            if prev_t_hr is not None and float(t_sim) > prev_t_hr:
                dt_hr = float(t_sim) - prev_t_hr
                t_mid = 0.5 * (prev_t_hr + float(t_sim))
                onset_w = 1.0 - math.exp(-t_mid / tau_onset_hr)
                # Gate biological resensitization sharply on stimulus absence (OAV < 1 -> prev_stim = 0 -> full recovery;
                # active stimulation OAV >= 5 -> prev_stim >= 0.20 -> k_rec < 0.01/hr so continuous wear adapts naturally)
                k_rec = np.exp(-prev_stim / 0.05) / tau_rec_hr
                decay = np.exp(-k_rec * dt_hr)
                # Exact analytical integral: as k_rec -> 0, (1 - exp(-k_rec * dt)) / k_rec -> dt
                int_factor = np.where(k_rec > 1e-6, (1.0 - decay) / np.maximum(1e-6, k_rec), dt_hr)
                cum_exposure = cum_exposure * decay + (onset_w * prev_stim) * int_factor
            cum_exposure_by_t[t_sim] = cum_exposure.copy()
            prev_t_hr = float(t_sim)
            prev_stim = np.array(
                [min(1.0, math.log10(max(1.0, o)) / 3.5) if o >= 1.0 else 0.0 for o in oav_s],
                dtype=np.float64,
            )

        trajectory: Dict[float, Dict[str, Any]] = {}
        for t_hr in sorted(time_points_hours):
            snap = sim_res["snapshots"][t_hr]
            b_list = [snap["components"][name]["nature_behavior_state_vector"] for name, _, _ in formula]
            b_tensor = torch.tensor([b_list], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                out = self.stage2_model.encode_formula(s_tensor, b_tensor, mask, smiles=[comp_smiles])
                out_single = self.stage2_model.encode_single_odorant(
                    s_tensor.squeeze(0), b_tensor.squeeze(0), smiles=comp_smiles
                )

            z_raw = out["z_manifold_norm"][0]
            z_mix_white = self.whiten_vector(z_raw).cpu()
            z_single_white = self.whiten_vector(out_single["z_manifold_norm"]).cpu()

            # Autoxidation summary
            m_ox_dict = {name: float(snap["components"][name]["nature_behavior_state_vector"][8]) for name, _, _ in formula}

            # Per-component physical telemetry (Stage 1 ODE output) + Pillar 1 ODT + Pillar 4 Psychophysical Dominance
            comp_phys = {}
            oav_arr = []
            rem_mass_arr = []
            for idx, (name, _, smi) in enumerate(formula):
                c_st = snap["components"][name]
                log_c_val = float(c_st["mucus_log10_c"])
                odt_i = comp_odts[idx]
                oav_i = 10.0 ** (log_c_val - odt_i)
                oav_arr.append(oav_i)
                rem_mass_arr.append(max(0.0, float(c_st["mass_remaining_mg"])))
                comp_phys[name] = {
                    "smiles": smi,
                    "mass_remaining_mg": round(float(c_st["mass_remaining_mg"]), 4),
                    "emission_rate_ug_s": round(float(c_st["emission_rate_ug_s"]), 6),
                    "mucus_log10_c": round(log_c_val, 2),
                    "odt_log10_c": round(float(odt_i), 2),
                    "oav": round(float(oav_i), 2),
                    "headspace_mole_fraction": round(float(c_st["headspace_mole_fraction"]), 4),
                    "delta_h_vap_kj_mol": float(c_st.get("delta_h_vap_kj_mol", 0.0)),
                    "boltzmann_escape_fraction": float(c_st.get("boltzmann_escape_fraction", 0.0)),
                }

            cum_exposure_t = cum_exposure_by_t[float(t_hr)]

            # Pillar 4: Laffort-Devos MW-dependent Stevens' Power-Law + Hill Receptor Ceiling + Adaptation + Flux + Vector Masking
            # Fitted on Snitz 2013 & Ravia 2020 human mixture perception data (prior-free).
            mp = self.mixture_psychophysics
            stevens_exps = np.clip(mp["stevens_base"] - mp["stevens_steric"] * comp_steric, 0.35, 0.85)
            raw_stevens = np.array(
                [max(0.0, o - 0.5) ** float(stevens_exps[i]) if o >= 1.0 else 0.0 for i, o in enumerate(oav_arr)],
                dtype=np.float64,
            )
            if np.sum(raw_stevens) <= 1e-12:
                raw_stevens = np.array(
                    [max(1e-9, o) ** float(stevens_exps[i]) for i, o in enumerate(oav_arr)],
                    dtype=np.float64,
                )
            sat_blend = 1.0 - math.exp(-max(0.0, float(t_hr)) / 2.5)
            s_half = float(mp["s_half_base"]) ** stevens_exps
            hill_sat = raw_stevens / (1.0 + (raw_stevens / s_half))
            intensities = (1.0 - sat_blend) * raw_stevens + sat_blend * hill_sat

            if t_hr > 0.0:
                rem_mass_np = np.array(rem_mass_arr, dtype=np.float64)
                rem_tot = max(1e-8, float(np.sum(rem_mass_np)))
                rem_frac = rem_mass_np / rem_tot
                # Heavy base fixatives (MW >= 205) and majority condensed-film carriers resist fast peripheral adaptation
                adapt_rate = 0.42 * (1.0 - 0.85 * comp_steric) * (1.0 - 0.45 * np.minimum(1.0, rem_frac / 0.35))
                adapt_gain = 1.0 / (1.0 + adapt_rate * cum_exposure_t)
                intensities = intensities * adapt_gain

            # At initial spray (t < 0.75h), if genuine high-flux volatile top notes exist (max_flux > 0.02 ug/s),
            # weight headspace dominance toward rapid-evaporating molecules rather than slow crystal fixatives.
            if self.use_heuristic_overrides and t_hr < 0.75:
                flux_arr = np.array([max(0.0, float(comp_phys[name]["emission_rate_ug_s"])) for name, _, _ in formula], dtype=np.float64)
                max_flux = float(np.max(flux_arr)) if n_f > 0 else 0.0
                if max_flux > 0.02:
                    exp_t = 0.42 * (1.0 - float(t_hr) / 0.75)
                    flux_eps = max(0.001, 0.05 * max_flux)
                    flux_mod = ((flux_arr + flux_eps) / (max_flux + flux_eps)) ** exp_t
                    intensities = intensities * flux_mod
            z_mat = F.normalize(z_single_white, p=2, dim=-1).numpy()
            cos_mat = np.clip(z_mat @ z_mat.T, 0.0, 1.0)
            mask_mat = mp["mask_base"] + mp["mask_cos"] * cos_mat
            i_share = intensities / max(1e-12, float(np.sum(intensities)))
            masked_denom = mask_mat @ i_share
            psych_raw = intensities / np.maximum(mp["mask_floor"], masked_denom)
            psych_sum = float(np.sum(psych_raw))
            occupancy = (psych_raw / psych_sum if psych_sum > 1e-12 else np.full(n_f, 1.0 / max(1, n_f))).tolist()

            # Unified Pillar 4 Mixture Manifold Vector (pooled with Stevens + Receptor Masking occupancy)
            w_occ = torch.tensor(occupancy, dtype=torch.float32).unsqueeze(-1)
            z_comp_white = F.normalize((z_single_white * w_occ).sum(dim=0), p=2, dim=-1)
            w_mix = float(mp["w_mix"])
            z_norm = F.normalize(w_mix * z_mix_white + (1.0 - w_mix) * z_comp_white, p=2, dim=-1)

            self._predict_v4_molecule_semantics_batch(
                [(smi, z_single_white[i]) for i, (_, _, smi) in enumerate(formula)]
            )
            v4_comp_sem = {
                name: self._predict_v4_molecule_semantics(smi, z_single_white[i])
                for i, (name, _, smi) in enumerate(formula)
            }

            trajectory[t_hr] = {
                "time_hours": t_hr,
                "temp_celsius": round(float(snap.get("temp_celsius", schedule.temp_c_at(t_hr))), 2),
                "z_manifold_norm": z_norm,
                "component_whitened_vectors": {
                    name: z_single_white[i] for i, (name, _, _) in enumerate(formula)
                },
                "v4_component_semantics": v4_comp_sem,
                "occupancy_weights": {name: round(float(occupancy[i]), 4) for i, (name, _, _) in enumerate(formula)},
                "autoxidation_levels": m_ox_dict,
                "total_surface_mass_mg": round(float(snap.get("total_surface_mass_mg", 0.0)), 4),
                "total_headspace_emission_ug_s": round(float(snap.get("total_headspace_emission_ug_s", 0.0)), 6),
                "total_mucus_log10_c": round(float(snap.get("total_mucus_log10_c", -4.0)), 2),
                "component_physical_states": comp_phys
            }

        return trajectory

    @staticmethod
    def _qualitative_strength_label(intensity_pct: float) -> str:
        if intensity_pct >= 80.0:
            return "Very Strong"
        if intensity_pct >= 60.0:
            return "Strong"
        if intensity_pct >= 35.0:
            return "Moderate"
        if intensity_pct >= 10.0:
            return "Light"
        if intensity_pct >= 1.0:
            return "Barely There"
        return "Faded"

    @staticmethod
    def _clean_coarse_display_label(coarse_name: str) -> str:
        """Removes pyramid phase suffixes (Top/Heart/Base Note) so labels remain phase-agnostic at any t."""
        mapping = {
            "Citrus Top Note": "Citrus",
            "Fruity Fresh Note": "Fruity",
            "Green / Herbal Note": "Green / Herbal",
            "Floral Heart Note": "Floral",
            "Rose / Rosy Note": "Rose",
            "Spicy Warm Note": "Spicy Warm",
            "Woody Base Note": "Woody",
            "Earthy / Patchouli Note": "Earthy / Patchouli",
            "Balsamic / Amber Note": "Balsamic / Amber",
            "Tonka / Coumarin Note": "Tonka / Coumarin",
            "Gourmand / Sweet Note": "Gourmand / Sweet",
            "Musky / Animalic Note": "Musky / Animalic",
            "Aldehydic / Sparkling Note": "Aldehydic",
            "Marine / Aquatic Note": "Marine / Aquatic",
            "Nutty / Pyrazine Note": "Nutty / Pyrazine",
            "Leather / Smoky Note": "Leather / Smoky",
            "Oxidized Byproduct": "Oxidized Byproduct",
        }
        return mapping.get(coarse_name, coarse_name.replace(" Top Note", "").replace(" Heart Note", "").replace(" Base Note", "").replace(" Note", "").strip())

    @staticmethod
    def _short_coarse_label(coarse_name: str) -> str:
        mapping = {
            "Citrus Top Note": "Citrus",
            "Fruity Fresh Note": "Fruity",
            "Green / Herbal Note": "Green Herbal",
            "Floral Heart Note": "Floral",
            "Rose / Rosy Note": "Rose",
            "Spicy Warm Note": "Spicy",
            "Woody Base Note": "Woody",
            "Earthy / Patchouli Note": "Earthy",
            "Balsamic / Amber Note": "Balsamic Amber",
            "Tonka / Coumarin Note": "Tonka",
            "Gourmand / Sweet Note": "Gourmand",
            "Musky / Animalic Note": "Musky",
            "Aldehydic / Sparkling Note": "Aldehydic",
            "Marine / Aquatic Note": "Marine",
            "Nutty / Pyrazine Note": "Nutty",
            "Leather / Smoky Note": "Smoky Leather",
            "Oxidized Byproduct": "Oxidized",
        }
        return mapping.get(coarse_name, coarse_name.split("/")[0].replace(" Note", "").strip())

    def _eval_discriminative_proto(
        self,
        proto: Dict[str, Any],
        z_eval: torch.Tensor,
        active_constituents: List[Tuple[str, torch.Tensor, float]],
        support_thresh: float = 0.10,
    ) -> Optional[Dict[str, Any]]:
        """Evaluates a single discriminative prototype with ingredient-support gating."""
        c_k = proto["centroid"].float()
        max_support = max(float(torch.dot(z_i, c_k).item()) for _, z_i, _ in active_constituents)
        if max_support < support_thresh:
            return None

        w_unit = proto.get("w_unit", c_k).float()
        w_norm = float(proto.get("w_norm", 4.0))
        bias = float(proto.get("bias", -1.0))

        cos_w = float(torch.dot(z_eval, w_unit).item())
        if int(proto.get("n_train_pos", 0)) == 0 and max_support < 0.70:
            return None
        if cos_w < 0.10:
            return None

        logit = cos_w * w_norm + bias
        z_logit = (logit - float(proto["mu_bg"])) / (float(proto["sigma_bg"]) + 1e-6)
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_logit - 1.0))))

        s_k = -logit
        cal_scores = proto["calibration_scores"]
        n_cal = len(cal_scores)
        count_ge = int(np.sum(cal_scores >= s_k))
        p_k = (1.0 + count_ge) / (n_cal + 1.0)

        drivers = [
            n for n, z_i, _ in sorted(
                active_constituents,
                key=lambda item: (float(torch.dot(item[1], w_unit).item()) * w_norm + bias) * math.log10(max(1.0, item[2]) + 1.0),
                reverse=True,
            )
            if float(torch.dot(z_i, c_k).item()) >= 0.08
        ]

        return {
            "tag_name": proto["tag_name"],
            "coarse_parents": list(proto.get("coarse_parents", [])),
            "logit": logit,
            "z_logit": z_logit,
            "prob": prob,
            "p_k": p_k,
            "confidence_pct": round(p_k * 100.0, 1),
            "drivers": drivers[:3],
        }

    def _resolve_family_specialist(
        self,
        cname: str,
        active_constituents: List[Tuple[str, Any, float]],
        stevens_loudness: Dict[str, float],
        eff_coarse_by_comp: Dict[str, Dict[str, float]],
        v4_comp_sem: Dict[str, Dict[str, Any]],
        min_prob: float = 0.55,
        min_margin: float = 0.10,
    ) -> Optional[Tuple[str, float, List[str]]]:
        """
        Step 3 & 4: Family-normalized within-group specialist resolution with entropy/margin gate.
        Returns (sub_note_name, conditional_prob, top_drivers) or None if abstract/flatly tied.
        """
        # Family-support weights across active constituents supporting coarse family `cname`
        fam_weights: Dict[str, float] = {}
        for n, _, _ in active_constituents:
            w_n = float(stevens_loudness.get(n, 0.0))
            p_c = float(eff_coarse_by_comp.get(n, {}).get(cname, 0.0))
            if w_n > 0.0 and p_c >= 0.45:
                fam_weights[n] = w_n * p_c
        if not fam_weights:
            for n, _, _ in active_constituents:
                w_n = float(stevens_loudness.get(n, 0.0))
                if w_n > 0.0:
                    fam_weights[n] = w_n * max(0.15, float(eff_coarse_by_comp.get(n, {}).get(cname, 0.0)))

        tot_fam_w = sum(fam_weights.values())
        if tot_fam_w <= 1e-8:
            return None

        spec_scores: Dict[str, float] = {}
        spec_drivers: Dict[str, List[Tuple[float, str]]] = {}
        for n, fw in fam_weights.items():
            nw = fw / tot_fam_w
            mol_sem = v4_comp_sem.get(n, {})
            specs = self._eval_specialist_for_family(mol_sem, cname) if mol_sem else {}
            for sname, sp in specs.items():
                sp_f = float(sp)
                spec_scores[sname] = spec_scores.get(sname, 0.0) + nw * sp_f
                spec_drivers.setdefault(sname, []).append((nw * sp_f, n))

        if not spec_scores:
            return None

        ranked = sorted(spec_scores.items(), key=lambda kv: -kv[1])
        s1_name, s1_prob = ranked[0]
        s2_prob = ranked[1][1] if len(ranked) > 1 else 0.0

        # Step 4 Entropy/Margin Gate: fall back to broad family if ambiguous/flatly tied
        if s1_prob < min_prob:
            return None
        if (s1_prob - s2_prob) < min_margin and s1_prob < 0.78:
            return None

        drv_list = [n for _, n in sorted(spec_drivers.get(s1_name, []), reverse=True)][:3]
        return s1_name, float(s1_prob), drv_list

    def _pool_audible_fine_facets(
        self,
        active_constituents: List[Tuple[str, Any, float]],
        stevens_loudness: Dict[str, float],
        eff_coarse_by_comp: Dict[str, Dict[str, float]],
        v4_comp_sem: Dict[str, Dict[str, Any]],
        generic_modifiers: set,
        include_specialists: bool = True,
        min_occ_score: float = 0.28,
        max_facets: int = 3,
        coarse_family_filter: Optional[str] = None,
        exclude_stopwords: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        """
        Pools calibrated specialist and fine descriptor probabilities across ALL audible
        components (OAV >= 1.0) weighted by occupancy_weights (stevens_loudness),
        returning the top 2-3 non-redundant fine facets above an occupancy-weighted threshold.
        """
        facet_scores: Dict[str, Dict[str, Any]] = {}

        for n, _, _ in active_constituents:
            w_n = float(stevens_loudness.get(n, 0.0))
            if w_n <= 1e-6:
                continue
            mol_sem = v4_comp_sem.get(n, {})
            if not mol_sem:
                continue

            # 1. Cross-family specialist facets for all coarse families active on component n
            if include_specialists:
                comp_coarse = eff_coarse_by_comp.get(n, {})
                for cname, p_c in comp_coarse.items():
                    if coarse_family_filter is not None and cname != coarse_family_filter:
                        continue
                    if float(p_c) < 0.38:
                        continue
                    specs = self._eval_specialist_for_family(mol_sem, cname)
                    for sname, sp in specs.items():
                        contrib = w_n * float(p_c) * float(sp)
                        if contrib <= 1e-4:
                            continue
                        entry = facet_scores.setdefault(
                            sname,
                            {
                                "name": sname,
                                "score": 0.0,
                                "source": "specialist",
                                "coarse_parent": cname,
                                "coarse_parents": [cname],
                                "drivers": [],
                            },
                        )
                        entry["score"] += contrib
                        entry["drivers"].append((contrib, n))

            # 2. Fine descriptor facets across coarse parents
            for fname, finfo in mol_sem.get("fine", {}).items():
                if exclude_stopwords and fname.strip().lower() in exclude_stopwords:
                    continue
                parents = list(finfo.get("coarse_parents", []))
                if coarse_family_filter is not None and coarse_family_filter not in parents:
                    continue
                mult = 0.55 if fname in generic_modifiers else 1.0
                contrib = w_n * float(finfo["prob"]) * mult
                if contrib <= 1e-4:
                    continue
                entry = facet_scores.setdefault(
                    fname,
                    {
                        "name": fname,
                        "score": 0.0,
                        "source": "fine",
                        "coarse_parent": (coarse_family_filter if coarse_family_filter else (parents[0] if parents else "")),
                        "coarse_parents": parents,
                        "drivers": [],
                    },
                )
                entry["score"] += contrib
                entry["drivers"].append((contrib, n))

        if not facet_scores:
            return []

        ranked = sorted(facet_scores.values(), key=lambda d: -d["score"])
        selected: List[Dict[str, Any]] = []
        seen_tokens: set = set()

        for item in ranked:
            if item["score"] < min_occ_score:
                continue
            # Token-level non-redundancy check (e.g., avoid "Woody" + "Cedarwood / Dry Wood" redundancy)
            raw_toks = {
                tok.strip().lower()
                for tok in item["name"].replace("/", " ").replace("-", " ").split()
                if len(tok.strip()) >= 4
            }
            if any(
                (t in seen_tokens) or any(t in st or st in t for st in seen_tokens)
                for t in raw_toks
            ):
                continue
            seen_tokens.update(raw_toks)
            selected.append({
                "name": item["name"],
                "score": round(float(item["score"]), 4),
                "source": item["source"],
                "coarse_parent": item["coarse_parent"],
                "coarse_parents": item.get("coarse_parents", []),
                "drivers": [n for _, n in sorted(item["drivers"], reverse=True)][:3],
            })
            if len(selected) >= max_facets:
                break

        return selected

    def predict_single_scent_at_t(
        self,
        snap: Dict[str, Any],
        user: Optional[UserProfile] = None,
        prev_tag_name: Optional[str] = None,
        max_intensity_envelope: Optional[float] = None,
        autoxidation_pct: Optional[float] = None,
        include_specialists: bool = True,
    ) -> Dict[str, Any]:
        """
        Variation C: Hybrid Discriminative Coarse-First + Dual-Note Accord Resolver:
          1. Weber-Fechner Log-OAV intensity (log10_max=3.5) with mixture suppression (gamma=0.75).
          2. Pairwise synergy residual on S^63 using OAV-modulated receptor occupancy.
          3. Discriminative Coarse-First resolution (16 families) with Ingredient-Support Gate.
          4. Dual-Note Accord naming when 2 coarse families are balanced (prob_2 >= 0.85 * prob_1),
             otherwise fine-grained facet resolution strictly within the winning coarse family.
        """
        comp_phys = snap.get("component_physical_states", {})
        comp_vecs = snap.get("component_whitened_vectors", {})
        occ_weights = snap.get("occupancy_weights", {})

        # 1. Per-component OAV and Mixture Suppression (gamma = 0.75)
        oavs: Dict[str, float] = {}
        gamma = 0.75
        suppression_sum = 0.0
        for name, c_data in comp_phys.items():
            log_c = float(c_data.get("mucus_log10_c", -12.0))
            odt = get_odor_detection_threshold(
                name,
                smiles=c_data.get("smiles", ""),
                use_empirical_table=self.use_empirical_odt_table,
                use_non_odorant_rules=self.use_non_odorant_rules,
            )
            oav_i = 10.0 ** (log_c - odt)
            oavs[name] = oav_i
            if oav_i > 0.0:
                suppression_sum += oav_i ** (1.0 / gamma)

        oav_eff = suppression_sum ** gamma if suppression_sum > 0.0 else 0.0

        if oav_eff < 1.0 or not self.coarse_prototypes or not comp_vecs:
            return {
                "smell_name": "Faded (Sub-threshold)",
                "coarse_parents": [],
                "intensity_pct": 0.0,
                "qualitative_strength": "Faded",
                "confidence_pct": 0.0,
                "driver_molecules": [],
                "oav_eff": round(float(oav_eff), 2),
                "_score": 0.0,
                "_raw_tag": None,
            }

        raw_intensity = float(np.clip((math.log10(oav_eff) / 3.5) * 100.0, 1.0, 100.0))
        # Physical headspace flux taper for late-stage drydown (when total emission drops < 0.02 ug/s)
        total_flux = float(snap.get("total_headspace_emission_ug_s", 1.0))
        if total_flux < 0.02:
            flux_taper = float(np.clip((math.log10(max(1e-7, total_flux)) + 5.5) / 3.8, 0.25, 1.0))
            raw_intensity = float(np.clip(raw_intensity * flux_taper, 1.0, 100.0))
        if user is not None:
            raw_intensity = float(np.clip(raw_intensity * getattr(user, "intensity_gain", 1.0), 1.0, 100.0))
        if max_intensity_envelope is not None:
            raw_intensity = min(raw_intensity, max_intensity_envelope)
        intensity_pct = round(raw_intensity, 1)
        qual_strength = self._qualitative_strength_label(intensity_pct)

        # 2. Pairwise Synergy Residual on S^63 (OAV-modulated receptor occupancy)
        names = list(comp_vecs.keys())
        raw_w = [
            max(0.0, float(occ_weights.get(n, 0.0))) * math.log10(1.0 + max(0.0, oavs.get(n, 0.0)))
            if oavs.get(n, 0.0) >= 1.0 else 0.0
            for n in names
        ]
        w_sum = sum(raw_w)
        if w_sum <= 1e-8:
            raw_w = [oavs.get(n, 0.0) for n in names]
            w_sum = sum(raw_w)
        weights = [w / max(1e-8, w_sum) for w in raw_w]
        vecs = [comp_vecs[n].float() for n in names]

        z_lin = torch.zeros(64, dtype=torch.float32)
        for w_i, z_i in zip(weights, vecs):
            z_lin = z_lin + w_i * z_i

        z_syn = torch.zeros(64, dtype=torch.float32)
        n_comp = len(vecs)
        if n_comp >= 2:
            for i in range(n_comp):
                for j in range(i + 1, n_comp):
                    pair_w = math.sqrt(max(0.0, weights[i] * weights[j]))
                    if pair_w > 1e-6:
                        z_pair = F.normalize(vecs[i] + vecs[j], p=2, dim=-1, eps=1e-6)
                        z_syn = z_syn + pair_w * z_pair
            z_mix = F.normalize(0.80 * z_lin + 0.20 * z_syn, p=2, dim=-1, eps=1e-6)
        else:
            z_mix = F.normalize(z_lin, p=2, dim=-1, eps=1e-6)

        z_eval = user.apply_receptor_sensitivity(z_mix) if user is not None else z_mix

        # 3. Active audible constituents (OAV >= 1.0) & Pillar 4 Psychophysical Dominance (Stevens' + Masking)
        active_constituents = [(n, vecs[idx], oavs.get(n, 0.0)) for idx, n in enumerate(names) if oavs.get(n, 0.0) >= 1.0]
        if not active_constituents:
            active_constituents = [(n, vecs[idx], oavs.get(n, 0.0)) for idx, n in enumerate(names)]

        if occ_weights and sum(max(0.0, float(occ_weights.get(n, 0.0))) for n, _, _ in active_constituents) > 1e-6:
            dom_raw = [max(0.0, float(occ_weights.get(n, 0.0))) for n, _, _ in active_constituents]
        else:
            dom_raw = [max(0.0, oav_i) ** 0.35 for _, _, oav_i in active_constituents]
        dom_sum = sum(dom_raw)
        stevens_loudness = {
            n: (val / dom_sum if dom_sum > 1e-8 else 1.0 / max(1, len(active_constituents)))
            for (n, _, _), val in zip(active_constituents, dom_raw)
        }
        constituent_eval_vecs = {
            n: (user.apply_receptor_sensitivity(z_i) if user is not None else z_i)
            for n, z_i, _ in active_constituents
        }
        v4_comp_sem = snap.get("v4_component_semantics", {})
        t_hr = float(snap.get("time_hours", 0.0))
        indolic_occ = sum(
            stevens_loudness[n]
            for n, _, _ in active_constituents
            if v4_comp_sem.get(n, {}).get("is_indolic", False)
        )
        indolic_max_oav = max(
            (oav_i for n, _, oav_i in active_constituents if v4_comp_sem.get(n, {}).get("is_indolic", False)),
            default=0.0,
        )
        indolic_shock = bool(self.use_heuristic_overrides and t_hr <= 1.0 and indolic_occ >= 0.25 and indolic_max_oav >= 150.0)

        # Phase 3: Malodor / Off-Note & Sulfurous Detection across active constituents
        rancid_occ_score = 0.0
        rancid_drivers: List[Tuple[float, str]] = []
        sulfurous_warning = False
        for n, _, oav_i in active_constituents:
            mal = v4_comp_sem.get(n, {}).get("malodor", {})
            p_rancid = float(mal.get("Rancid / Sweaty Off-Note", 0.0))
            p_sulfur = float(mal.get("Sulfurous / Thiol Off-Note", 0.0))
            if p_rancid >= 0.72 and oav_i >= 3.0:
                c_r = stevens_loudness[n] * p_rancid
                rancid_occ_score += c_r
                rancid_drivers.append((c_r, n))
            if p_sulfur >= 0.70 and oav_i >= 100.0:
                sulfurous_warning = True

        if rancid_drivers and rancid_occ_score >= 0.42:
            rancid_drivers.sort(reverse=True)
            drv_names = [n for _, n in rancid_drivers][:3]
            return {
                "smell_name": "Off-Note: Rancid / Sweaty",
                "coarse_parents": ["Musky / Animalic Note"],
                "intensity_pct": intensity_pct,
                "qualitative_strength": qual_strength,
                "confidence_pct": round(min(99.0, rancid_occ_score * 100.0), 1),
                "driver_molecules": drv_names,
                "oav_eff": round(float(oav_eff), 2),
                "autoxidation_warning": bool(autoxidation_pct is not None and autoxidation_pct >= 5.0),
                "malodor_warning": True,
                "sulfurous_warning": sulfurous_warning,
                "_score": 9.99,
                "_raw_tag": "Off-Note: Rancid / Sweaty",
            }

        if indolic_shock:
            ind_drivers = [
                n for n, _, _ in sorted(active_constituents, key=lambda x: -x[2])
                if v4_comp_sem.get(n, {}).get("is_indolic", False)
            ][:3]
            return {
                "smell_name": "Animalic (Indolic Shock)",
                "coarse_parents": ["Musky / Animalic Note"],
                "intensity_pct": intensity_pct,
                "qualitative_strength": qual_strength,
                "confidence_pct": round(min(99.0, 50.0 + indolic_occ * 50.0), 1),
                "driver_molecules": ind_drivers,
                "oav_eff": round(float(oav_eff), 2),
                "autoxidation_warning": bool(autoxidation_pct is not None and autoxidation_pct >= 5.0),
                "malodor_warning": False,
                "sulfurous_warning": sulfurous_warning,
                "_score": 9.5,
                "_raw_tag": "Animalic (Indolic Shock)",
            }

        # Concentration-dependent receptor valence shift (Fix 2) & late-drydown musk anchoring (Fix 3):
        # 1) Diluted indolics shift from fecal/leather smoke -> white floral jasmine ONLY when truly diluted
        #    (OAV < 250) OR supported by a co-active non-indolic floral companion (occ >= 0.16).
        #    At late drydown (t >= 12h) without a strong floral companion, persistent high-OAV indolics
        #    contribute to the sensual animalic-musk base alongside macrocyclic musks instead of forcing Floral.
        # 2) Diluted volatile organosulfur thiols (0.25h..8h) shift toward tropical/grapefruit Fruity Fresh Note
        # 3) Late-drydown heavy musks (MW >= 220 or macrocycle, t >= 8h) resist 4x v4 confidence attenuation
        floral_companion_occ = sum(
            stevens_loudness[n]
            for n, _, _ in active_constituents
            if not v4_comp_sem.get(n, {}).get("is_indolic", False)
            and max(
                float(v4_comp_sem.get(n, {}).get("coarse", {}).get("Floral Heart Note", 0.0)),
                float(v4_comp_sem.get(n, {}).get("coarse", {}).get("Rose / Rosy Note", 0.0)),
            ) >= 0.65
        )
        diluted_indolic_set = (
            {
                n for n, _, oav_i in active_constituents
                if v4_comp_sem.get(n, {}).get("is_indolic", False)
                and not indolic_shock
                and (t_hr > 1.0 or indolic_occ < 0.25)
                and (
                    oav_i < 250.0
                    or (floral_companion_occ >= 0.16 and t_hr < 12.0)
                    or (floral_companion_occ >= 0.30)
                )
            }
            if self.use_heuristic_overrides
            else set()
        )
        late_animalic_indolic_set = (
            {
                n for n, _, oav_i in active_constituents
                if v4_comp_sem.get(n, {}).get("is_indolic", False)
                and not indolic_shock
                and n not in diluted_indolic_set
                and t_hr >= 12.0
            }
            if self.use_heuristic_overrides
            else set()
        )
        diluted_thiol_set = (
            {
                n for n, _, oav_i in active_constituents
                if float(v4_comp_sem.get(n, {}).get("malodor", {}).get("Sulfurous / Thiol Off-Note", 0.0)) >= 0.70
                and 0.25 <= t_hr <= 8.0
                and oav_i >= 1.0
            }
            if self.use_heuristic_overrides
            else set()
        )
        generic_modifiers = {
            "Sweet", "Fresh", "Dry", "Oily", "Fatty", "Pungent",
            "Warm", "Sharp", "Mild", "Musty", "Burnt",
        }
        eff_coarse_by_comp: Dict[str, Dict[str, float]] = {}
        for n, _, oav_i in active_constituents:
            m_info = v4_comp_sem.get(n, {})
            mc = {k: float(v) for k, v in m_info.get("coarse", {}).items()}
            # Reinforce coarse scores only for the molecule's near-peak coarse families when a specific
            # (non-generic) fine descriptor in that family is strongly active (>= 0.80), avoiding off-peak bleed.
            p_peak_raw = max((float(v) for v in mc.values()), default=0.0)
            for fname, finfo in m_info.get("fine", {}).items():
                if fname in generic_modifiers:
                    continue
                fp = float(finfo.get("prob", 0.0))
                if fp >= 0.88:
                    for p_cn in finfo.get("coarse_parents", []):
                        if p_cn in mc and mc[p_cn] >= 0.50 and mc[p_cn] >= 0.75 * p_peak_raw:
                            alpha_f = 0.55 if mc[p_cn] < 0.75 else 0.30
                            mc[p_cn] = max(mc[p_cn], (1.0 - alpha_f) * mc[p_cn] + alpha_f * fp)
                elif fp >= 0.80:
                    for p_cn in finfo.get("coarse_parents", []):
                        if p_cn in mc and mc[p_cn] >= 0.55 and mc[p_cn] >= 0.85 * p_peak_raw:
                            mc[p_cn] = max(mc[p_cn], 0.70 * mc[p_cn] + 0.30 * fp)
            if n in diluted_indolic_set:
                mc["Leather / Smoky Note"] = mc.get("Leather / Smoky Note", 0.0) * 0.20
                mc["Earthy / Patchouli Note"] = mc.get("Earthy / Patchouli Note", 0.0) * 0.45
                mc["Floral Heart Note"] = max(mc.get("Floral Heart Note", 0.0), 0.88)
            elif n in late_animalic_indolic_set:
                mc["Leather / Smoky Note"] = mc.get("Leather / Smoky Note", 0.0) * 0.35
                mc["Musky / Animalic Note"] = max(mc.get("Musky / Animalic Note", 0.0), 0.86)
            if n in diluted_thiol_set:
                mc["Fruity Fresh Note"] = max(mc.get("Fruity Fresh Note", 0.0), 0.90)
                if t_hr >= 0.50:
                    mc["Citrus Top Note"] = mc.get("Citrus Top Note", 0.0) * 0.45
            p_musk_raw = mc.get("Musky / Animalic Note", 0.0)
            is_heavy_musk = (
                self.use_heuristic_overrides
                and (float(m_info.get("mw", 0.0)) >= 220.0 or bool(m_info.get("is_macrocyclic", False)))
                and p_musk_raw >= 0.35
                and not bool(m_info.get("is_indolic", False))
            )
            if t_hr >= 8.0 and is_heavy_musk and stevens_loudness[n] >= 0.12 and oav_i >= 1.0:
                mc["Musky / Animalic Note"] = max(p_musk_raw, 0.88)
                mc["Floral Heart Note"] = mc.get("Floral Heart Note", 0.0) * 0.65
            eff_coarse_by_comp[n] = mc

        # 4. Step 1 (Coarse-First Subspace Accord Decomposition):
        # Fuse Pillar 2 v4 Semantic Classifier (4,842 mols) + Stage 2/3 Manifold Cosine Projection
        coarse_evals: List[Dict[str, Any]] = []
        for cname, cproto in self.coarse_prototypes.items():
            if "oxid" in cname.lower():
                continue

            c_k = cproto["centroid"].float()
            n_tr_pos = int(cproto.get("n_train_pos", 0))
            min_sup = 0.72 if n_tr_pos < 25 else 0.48
            min_cos_w = 0.68 if n_tr_pos < 25 else 0.12
            max_support = max(float(torch.dot(z_i, c_k).item()) for _, z_i, _ in active_constituents)

            # Pillar 2 v4 coarse probability weighted by Pillar 4 psychophysical dominance
            # Sharpen per-molecule v4 coarse probs relative to each molecule's peak v4 score
            # so multi-label classifier bleed (e.g. 0.75-0.85 off-target probs) does not drown out true families.
            v4_energy = 0.0
            v4_max_p = 0.0
            v4_primary_mass = 0.0
            v4_drivers_scored: List[Tuple[float, str]] = []
            for n, _, _ in active_constituents:
                mol_coarse = eff_coarse_by_comp.get(n, {})
                p_v4 = float(mol_coarse.get(cname, 0.0))
                p_mol_peak = max((float(v) for v in mol_coarse.values()), default=1.0)
                if p_v4 > v4_max_p:
                    v4_max_p = p_v4
                if p_v4 >= p_mol_peak - 0.02 and p_v4 >= 0.50:
                    v4_primary_mass += stevens_loudness[n]
                # Keep true co-active coarse signals (e.g. Musky/Woody alongside Gourmand/Floral) without letting weak bleed dominate
                spec_floor = max(0.55, 0.68 * p_mol_peak)
                if p_v4 >= spec_floor:
                    rel_spec = (p_v4 / max(p_mol_peak, 1e-6)) ** 1.5
                    c_v4 = stevens_loudness[n] * ((p_v4 - 0.38) / 0.62) * rel_spec
                    v4_energy += c_v4
                    v4_drivers_scored.append((c_v4, n))

            if max_support < min_sup and v4_max_p < 0.55:
                continue
            if n_tr_pos == 0 and max_support < 0.75 and v4_max_p < 0.60:
                continue

            w_unit = cproto.get("w_unit", c_k).float()
            w_norm = float(cproto.get("w_norm", 4.0))
            bias = float(cproto.get("bias", -1.0))
            mu_bg = float(cproto["mu_bg"])
            sigma_bg = float(cproto["sigma_bg"]) + 1e-6

            cos_mix = float(torch.dot(z_eval, w_unit).item())
            cos_mix_c = float(torch.dot(z_eval, c_k).item())
            logit_mix = cos_mix * w_norm + bias
            z_logit_mix = (logit_mix - mu_bg) / sigma_bg

            subspace_energy = 0.0
            best_driver_name = ""
            best_driver_contrib = -1.0
            best_driver_logit = logit_mix
            drivers_scored: List[Tuple[float, str]] = []

            for n, z_i, oav_i in active_constituents:
                cos_c = float(torch.dot(z_i, c_k).item())
                cos_w = float(torch.dot(constituent_eval_vecs[n], w_unit).item())
                if cos_c >= min_sup and (cos_w >= min_cos_w or (n_tr_pos >= 25 and cos_c >= 0.50)):
                    logit_i = cos_w * w_norm + bias
                    z_log_i = (logit_i - mu_bg) / sigma_bg
                    centroid_boost = 2.6 * max(0.0, cos_c - 0.42)
                    raw_eff = 0.65 * max(0.0, z_log_i) + centroid_boost
                    eff_signal = 2.4 * math.tanh(raw_eff / 2.4)
                    if n_tr_pos < 25:
                        eff_signal *= 0.68
                    if eff_signal > 0.0:
                        contrib = stevens_loudness[n] * eff_signal
                        if cname == "Leather / Smoky Note" and (n in diluted_indolic_set or n in late_animalic_indolic_set):
                            contrib *= 0.20
                        subspace_energy += contrib
                        drivers_scored.append((contrib, n))
                        if contrib > best_driver_contrib:
                            best_driver_contrib = contrib
                            best_driver_name = n
                            best_driver_logit = logit_i

            if v4_drivers_scored:
                v4_drivers_scored.sort(reverse=True)
                if not best_driver_name or (2.40 * v4_drivers_scored[0][0]) >= (0.65 * best_driver_contrib):
                    best_driver_name = v4_drivers_scored[0][1]

            if subspace_energy <= 0.0 and v4_energy < 0.25 and (cos_mix < 0.12 or (z_logit_mix <= 0.0 and cos_mix_c < min_sup)):
                continue

            user_bias = getattr(user, "family_bias", {}).get(cproto["tag_name"], 0.0) if user is not None else 0.0
            mix_bonus = 0.25 * max(0.0, z_logit_mix) + 0.50 * max(0.0, cos_mix_c - 0.42)
            if n_tr_pos < 25:
                mix_bonus *= 0.68
            accord_score = 0.65 * subspace_energy + 2.40 * v4_energy + 0.35 * mix_bonus + float(user_bias)
            eff_logit = max(logit_mix, best_driver_logit)
            s_k = -eff_logit
            cal_scores = cproto["calibration_scores"]
            n_cal = len(cal_scores)
            p_k = (1.0 + int(np.sum(cal_scores >= s_k))) / (n_cal + 1.0)
            if v4_max_p > 0.5:
                p_k = max(p_k, min(0.99, v4_energy + 0.25 * v4_max_p))

            merged_drv = sorted(
                [(2.40 * w, n) for w, n in v4_drivers_scored] + [(0.65 * w, n) for w, n in drivers_scored],
                reverse=True,
            )
            drivers = list(dict.fromkeys(n for _, n in merged_drv))[:3]
            if not drivers:
                drivers = [max(active_constituents, key=lambda x: x[2])[0]]
                best_driver_name = drivers[0]

            coarse_evals.append({
                "tag_name": cproto["tag_name"],
                "coarse_parents": [cproto["tag_name"]],
                "logit": eff_logit,
                "z_logit": z_logit_mix,
                "accord_score": accord_score,
                "p_k": p_k,
                "confidence_pct": round(p_k * 100.0, 1),
                "drivers": drivers,
                "primary_driver": best_driver_name,
                "primary_mass": v4_primary_mass,
            })

        if not coarse_evals:
            v4_fallback: Dict[str, float] = {}
            for n, _, _ in active_constituents:
                for cname, p_val in v4_comp_sem.get(n, {}).get("coarse", {}).items():
                    v4_fallback[cname] = v4_fallback.get(cname, 0.0) + stevens_loudness[n] * float(p_val)
            best_driver = max(active_constituents, key=lambda x: x[2])[0]
            if v4_fallback:
                best_cname, best_score = max(v4_fallback.items(), key=lambda kv: kv[1])
                return {
                    "smell_name": self._clean_coarse_display_label(best_cname),
                    "coarse_parents": [best_cname],
                    "intensity_pct": intensity_pct,
                    "qualitative_strength": qual_strength,
                    "confidence_pct": round(min(95.0, max(50.0, best_score * 100.0)), 1),
                    "driver_molecules": [best_driver],
                    "oav_eff": round(float(oav_eff), 2),
                    "_score": round(float(best_score), 4),
                    "_raw_tag": best_cname,
                }
            return {
                "smell_name": best_driver,
                "coarse_parents": [],
                "intensity_pct": intensity_pct,
                "qualitative_strength": qual_strength,
                "confidence_pct": 50.0,
                "driver_molecules": [best_driver],
                "oav_eff": round(float(oav_eff), 2),
                "_score": 0.0,
                "_raw_tag": None,
            }

        coarse_evals.sort(key=lambda x: x["accord_score"], reverse=True)
        c1 = coarse_evals[0]
        c2 = coarse_evals[1] if len(coarse_evals) > 1 else None
        # If c2 shares the exact same primary driver as c1 (e.g. a co-facet of the same molecule)
        # and c3 comes from a distinct co-active driver (e.g. Ethylene Brassylate in Musky), consider c3.
        if (
            c2 is not None
            and len(coarse_evals) > 2
            and c1.get("primary_driver") == c2.get("primary_driver")
            and coarse_evals[2].get("primary_driver")
            and coarse_evals[2]["primary_driver"] != c1.get("primary_driver")
            and (
                coarse_evals[2]["accord_score"] >= 0.58 * c1["accord_score"]
                or (t_hr >= 8.0 and coarse_evals[2]["tag_name"] == "Musky / Animalic Note" and coarse_evals[2]["accord_score"] >= 0.32 * c1["accord_score"])
            )
        ):
            c2 = coarse_evals[2]

        # Build candidate resolution options (Single-Family Facet vs Dual-Note Accord)
        resolved_candidates: Dict[str, Dict[str, Any]] = {}

        # Option A: Winning Coarse Family itself (phase-free display label)
        c1_clean = self._clean_coarse_display_label(c1["tag_name"])
        resolved_candidates[c1_clean] = {
            "smell_name": c1_clean,
            "coarse_parents": [c1["tag_name"]],
            "score": c1["accord_score"],
            "confidence_pct": c1["confidence_pct"],
            "drivers": c1["drivers"],
        }

        # If c2 lacks a genuine primary driver in a complex blend (>=5 active molecules) because
        # secondary descriptors from other families stuffed the vote (e.g. Floral/Green molecules
        # carrying weak Citrus sub-tags), promote a genuine co-active c3 if available.
        n_active_mols = sum(1 for n, _, _ in active_constituents if stevens_loudness.get(n, 0.0) >= 0.05)

        def _is_true_primary_driver(cand_eval: Dict[str, Any]) -> bool:
            drv = cand_eval.get("primary_driver") or ""
            mc_d = eff_coarse_by_comp.get(drv, {})
            if not mc_d:
                return True
            pk = max((float(v) for v in mc_d.values()), default=0.0)
            return float(mc_d.get(cand_eval["tag_name"], 0.0)) >= pk - 0.02

        if c2 is not None and n_active_mols >= 5:
            c2_pm = float(c2.get("primary_mass", 0.0))
            if not _is_true_primary_driver(c2) and c2_pm < 0.18 and c2["tag_name"] != "Musky / Animalic Note":
                alt_c2 = None
                for cand in coarse_evals[2:]:
                    if (
                        _is_true_primary_driver(cand)
                        and float(cand.get("primary_mass", 0.0)) >= 0.18
                        and cand.get("primary_driver")
                        and cand["primary_driver"] != c1.get("primary_driver")
                        and cand["accord_score"] >= 0.58 * c1["accord_score"]
                    ):
                        alt_c2 = cand
                        break
                if alt_c2 is not None:
                    c2 = alt_c2

        # Option B: Dual-Note Accord when 2nd coarse family is co-active
        # Distinct molecular drivers allow true multi-note accords without ODT dominance masking
        if c2 is not None:
            c2_drv = c2.get("primary_driver") or ""
            c2_pm = float(c2.get("primary_mass", 0.0))
            vote_stuffed_c2 = (
                n_active_mols >= 5
                and not _is_true_primary_driver(c2)
                and c2_pm < 0.18
                and c2["tag_name"] != "Musky / Animalic Note"
            )
            distinct_drivers = bool(
                c1.get("primary_driver")
                and c2_drv
                and c1["primary_driver"] != c2_drv
                and not vote_stuffed_c2
            )
            late_musk_coanchor = bool(
                t_hr >= 8.0
                and c1.get("primary_driver")
                and c2_drv
                and c1["primary_driver"] != c2_drv
                and c2["tag_name"] == "Musky / Animalic Note"
            )
            c2_ratio_thresh = 0.32 if late_musk_coanchor else (0.58 if distinct_drivers else 0.85)
            c2_floor = 0.40 if late_musk_coanchor else (0.70 if distinct_drivers else 1.15)
        else:
            distinct_drivers = False
            c2_ratio_thresh = 1.0
            c2_floor = 999.0

        coarse_stopwords = (
            {str(w).strip().lower() for w in (self.v4_semantic_bundle or {}).get("coarse_mirror_stopwords", [])}
            | {w.lower() for w in generic_modifiers}
            | {"aldehydic", "leathery", "smoky", "nutty", "musk", "animal", "coumarinic"}
            | {
                "gasoline", "gassy", "solvent", "catty", "fishy", "meaty", "beefy",
                "chicken", "brothy", "cabbage", "onion", "garlic", "potato",
                "cheesy", "alliaceous", "sulfurous", "sulfur", "rotten", "fecal",
                "putrid", "food like",
            }
        )
        if sulfurous_warning:
            coarse_stopwords -= {"sulfurous", "sulfur", "alliaceous", "cabbage", "onion", "garlic", "catty"}

        # Pool calibrated fine/specialist facets across ALL audible drivers (OAV >= 1.0)
        pooled_facets = self._pool_audible_fine_facets(
            active_constituents=active_constituents,
            stevens_loudness=stevens_loudness,
            eff_coarse_by_comp=eff_coarse_by_comp,
            v4_comp_sem=v4_comp_sem,
            generic_modifiers=generic_modifiers,
            include_specialists=include_specialists,
            min_occ_score=0.28,
            max_facets=3,
            exclude_stopwords=coarse_stopwords,
        )
        fine_notes = [f["name"] for f in pooled_facets]

        if c2 is not None and c2["accord_score"] >= c2_floor and c2["accord_score"] >= c2_ratio_thresh * c1["accord_score"]:
            c1_short = self._short_coarse_label(c1["tag_name"])
            c2_short = self._short_coarse_label(c2["tag_name"])
            sp1 = self._resolve_family_specialist(
                c1["tag_name"], active_constituents, stevens_loudness, eff_coarse_by_comp, v4_comp_sem,
                min_prob=0.62, min_margin=0.12,
            ) if include_specialists else None
            sp2 = self._resolve_family_specialist(
                c2["tag_name"], active_constituents, stevens_loudness, eff_coarse_by_comp, v4_comp_sem,
                min_prob=0.62, min_margin=0.12,
            ) if include_specialists else None
            def _fmt_dual(short_lbl: str, sp_res: Optional[Tuple[str, float, List[str]]]) -> str:
                if sp_res is None:
                    return short_lbl
                sub_compact = sp_res[0].split(" / ")[0].strip()
                return short_lbl if sub_compact.lower() in short_lbl.lower() else f"{short_lbl} ({sub_compact})"

            accord_name = f"{_fmt_dual(c1_short, sp1)} + {_fmt_dual(c2_short, sp2)}"
            merged_drivers = list(dict.fromkeys(
                [d for d in [c1.get("primary_driver"), c2.get("primary_driver")] if d]
                + c1["drivers"] + c2["drivers"]
            ))[:3]
            resolved_candidates[accord_name] = {
                "smell_name": accord_name,
                "coarse_parents": [c1["tag_name"], c2["tag_name"]],
                "score": max(c1["accord_score"] * 1.05, 0.5 * (c1["accord_score"] + c2["accord_score"]) * 1.15),
                "confidence_pct": round(0.5 * (c1["confidence_pct"] + c2["confidence_pct"]), 1),
                "drivers": merged_drivers,
            }
        else:
            # Option C: Family-pure fine/specialist facet resolution for C1 only
            c1_short = self._short_coarse_label(c1["tag_name"])
            sp_best = self._resolve_family_specialist(
                c1["tag_name"], active_constituents, stevens_loudness, eff_coarse_by_comp, v4_comp_sem,
                min_prob=0.55, min_margin=0.10,
            ) if include_specialists else None

            c1_facets = self._pool_audible_fine_facets(
                active_constituents=active_constituents,
                stevens_loudness=stevens_loudness,
                eff_coarse_by_comp=eff_coarse_by_comp,
                v4_comp_sem=v4_comp_sem,
                generic_modifiers=generic_modifiers,
                include_specialists=include_specialists,
                min_occ_score=0.28,
                max_facets=2,
                coarse_family_filter=c1["tag_name"],
                exclude_stopwords=coarse_stopwords,
            )

            facet_labels: List[str] = []
            facet_parents: List[str] = [c1["tag_name"]]
            facet_drivers: List[str] = []
            best_facet_conf = 0.0

            if sp_best is not None:
                best_fn, best_prob, drv_list = sp_best
                if best_fn.lower() not in c1_short.lower():
                    facet_labels.append(best_fn)
                facet_drivers.extend(drv_list or [])
                best_facet_conf = max(best_facet_conf, best_prob * 100.0)
                for f in c1_facets:
                    if f["source"] != "specialist":
                        continue
                    fn_compact = f["name"].split(" / ")[0].strip()
                    if fn_compact.lower() in c1_short.lower():
                        continue
                    if any(fn_compact.lower() in fl.lower() or fl.lower() in fn_compact.lower() for fl in facet_labels):
                        continue
                    facet_labels.append(f["name"] if not facet_labels else fn_compact)
                    facet_drivers.extend(f.get("drivers", []))
                    best_facet_conf = max(best_facet_conf, min(99.0, float(f["score"]) * 100.0))
                    if len(facet_labels) >= 2:
                        break
            else:
                ordered_c1 = [f for f in c1_facets if f["source"] == "specialist"] + [
                    f for f in c1_facets if f["source"] != "specialist"
                ]
                for f in ordered_c1:
                    fn_compact = f["name"].split(" / ")[0].strip()
                    if fn_compact.lower() in c1_short.lower():
                        continue
                    if any(fn_compact.lower() in fl.lower() or fl.lower() in fn_compact.lower() for fl in facet_labels):
                        continue
                    facet_labels.append(f["name"] if not facet_labels else fn_compact)
                    facet_drivers.extend(f.get("drivers", []))
                    best_facet_conf = max(best_facet_conf, min(99.0, float(f["score"]) * 100.0))
                    if len(facet_labels) >= 2:
                        break

            if facet_labels:
                display_fine = f"{c1_short} ({', '.join(facet_labels)})"
                merged_drv = list(dict.fromkeys(facet_drivers + c1["drivers"]))[:3]
                resolved_candidates[display_fine] = {
                    "smell_name": display_fine,
                    "coarse_parents": facet_parents,
                    "score": c1["accord_score"] * 1.04,
                    "confidence_pct": round(min(99.0, max(c1["confidence_pct"] * 0.85, best_facet_conf)), 1),
                    "drivers": merged_drv or c1["drivers"],
                }

        best_key = max(resolved_candidates.keys(), key=lambda k: resolved_candidates[k]["score"])
        winner = resolved_candidates[best_key]

        # Light Temporal Hysteresis (1.03x)
        if prev_tag_name and prev_tag_name in resolved_candidates:
            prev_cand = resolved_candidates[prev_tag_name]
            if winner["score"] < 1.03 * prev_cand["score"]:
                winner = prev_cand

        mol_primary_coarse = {}
        for n, _, _ in active_constituents:
            mc_n = eff_coarse_by_comp.get(n, {})
            if mc_n:
                pk_n = max(float(v) for v in mc_n.values())
                mol_primary_coarse[n] = [k for k, v in mc_n.items() if float(v) >= pk_n - 0.05]

        return {
            "smell_name": winner["smell_name"],
            "fine_notes": fine_notes,
            "coarse_parents": winner["coarse_parents"],
            "intensity_pct": intensity_pct,
            "qualitative_strength": qual_strength,
            "confidence_pct": winner["confidence_pct"],
            "driver_molecules": winner["drivers"],
            "oav_eff": round(float(oav_eff), 2),
            "autoxidation_warning": bool(autoxidation_pct is not None and autoxidation_pct >= 5.0),
            "malodor_warning": bool(rancid_drivers and rancid_occ_score >= 0.42),
            "sulfurous_warning": sulfurous_warning,
            "_score": round(float(winner["score"]), 4),
            "_raw_tag": winner["smell_name"],
            "_mol_primary_coarse": mol_primary_coarse,
        }

    def consolidate_scent_zones(
        self,
        snapshots_list: List[Dict[str, Any]],
        max_active_zones: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Consolidates raw per-timestamp scent winners into <= max_active_zones
        contiguous Top/Heart/Base zones (+ optional Faded tail), removing
        same-family synonyms, A->B->A ping-pongs, and 1-step opening slivers.
        """
        if len(snapshots_list) <= 1:
            return snapshots_list

        def _is_faded(snap: Dict[str, Any]) -> bool:
            ds = snap.get("dominant_single_scent", {})
            name = ds.get("smell_name", "")
            return name.startswith("Faded") or float(ds.get("intensity_pct", 0.0)) <= 0.0

        def _primary_family(label: str, coarse_parents: List[str]) -> str:
            if coarse_parents:
                return coarse_parents[0]
            return label.split("+")[0].split("•")[0].strip()

        def _specificity(label: str, coarse_parents: List[str]) -> int:
            if " + " in label or "•" in label:
                return 2
            if coarse_parents and label != self._clean_coarse_display_label(coarse_parents[0]):
                return 2
            return 1

        def _pick_best_label(indices: List[int]) -> Tuple[str, List[str]]:
            stats: Dict[str, Dict[str, Any]] = {}
            for idx in indices:
                ds = snapshots_list[idx]["dominant_single_scent"]
                lbl = ds["smell_name"]
                cp = list(ds.get("coarse_parents", []))
                inten = float(ds.get("intensity_pct", 0.0))
                if lbl not in stats:
                    stats[lbl] = {
                        "count": 0,
                        "max_inten": inten,
                        "spec": _specificity(lbl, cp),
                        "cp": cp,
                    }
                stats[lbl]["count"] += 1
                stats[lbl]["max_inten"] = max(stats[lbl]["max_inten"], inten)
            best_lbl = max(
                stats.keys(),
                key=lambda k: (stats[k]["count"], stats[k]["spec"], stats[k]["max_inten"]),
            )
            return best_lbl, stats[best_lbl]["cp"]

        def _make_zone(indices: List[int], label: Optional[str] = None, cp: Optional[List[str]] = None) -> Dict[str, Any]:
            if label is None or cp is None:
                label, cp = _pick_best_label(indices)
            intens = [float(snapshots_list[i]["dominant_single_scent"].get("intensity_pct", 0.0)) for i in indices]
            return {
                "indices": list(indices),
                "label": label,
                "coarse_parents": list(cp),
                "max_inten": max(intens) if intens else 0.0,
                "mean_inten": sum(intens) / max(1, len(intens)),
            }

        def _same_family(z1: Dict[str, Any], z2: Dict[str, Any]) -> bool:
            if z1["label"] == z2["label"]:
                return True
            cp1 = z1.get("coarse_parents") or []
            cp2 = z2.get("coarse_parents") or []
            # Treat swapped dual accords (e.g. "Citrus + Floral" vs "Floral + Citrus") as same family
            if cp1 and cp2 and set(cp1) == set(cp2):
                return True
            return False

        def _merge_same_family_runs(zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not zones:
                return zones
            merged: List[Dict[str, Any]] = [zones[0]]
            for z in zones[1:]:
                if _same_family(merged[-1], z):
                    comb_idx = merged[-1]["indices"] + z["indices"]
                    merged[-1] = _make_zone(comb_idx)
                else:
                    merged.append(z)
            return merged

        def _eliminate_ping_pongs(zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            changed = True
            while changed and len(zones) >= 3:
                changed = False
                for i in range(1, len(zones) - 1):
                    if len(zones[i]["indices"]) == 1 and _same_family(zones[i - 1], zones[i + 1]):
                        # Preserve genuine thermal-bloom middle peaks that introduce a completely disjoint family at higher intensity
                        outer_cp = set(zones[i - 1]["coarse_parents"]) | set(zones[i + 1]["coarse_parents"])
                        is_disjoint_peak = (
                            not (set(zones[i]["coarse_parents"]) & outer_cp)
                            and zones[i]["max_inten"] >= max(zones[i - 1]["max_inten"], zones[i + 1]["max_inten"])
                        )
                        if is_disjoint_peak:
                            continue
                        comb_idx = zones[i - 1]["indices"] + zones[i]["indices"] + zones[i + 1]["indices"]
                        outer_lbl, outer_cp_list = _pick_best_label(zones[i - 1]["indices"] + zones[i + 1]["indices"])
                        zones[i - 1 : i + 2] = [_make_zone(comb_idx, outer_lbl, outer_cp_list)]
                        changed = True
                        break
            return zones

        def _merge_pair(donor: Dict[str, Any], host: Dict[str, Any], left_first: bool) -> Dict[str, Any]:
            comb_idx = (donor["indices"] + host["indices"]) if left_first else (host["indices"] + donor["indices"])
            if _same_family(donor, host):
                return _make_zone(comb_idx)
            return _make_zone(comb_idx, host["label"], host["coarse_parents"])

        def _occ_cosine(idx_a: int, idx_b: int) -> float:
            occ_a = snapshots_list[idx_a].get("occupancy_weights") or {}
            occ_b = snapshots_list[idx_b].get("occupancy_weights") or {}
            if not occ_a or not occ_b:
                return 0.0
            dot = sum(float(v) * float(occ_b.get(k, 0.0)) for k, v in occ_a.items())
            na = math.sqrt(sum(float(v) * float(v) for v in occ_a.values()))
            nb = math.sqrt(sum(float(v) * float(v) for v in occ_b.values()))
            return dot / (na * nb) if (na > 1e-12 and nb > 1e-12) else 0.0

        def _dom_mol(idx_s: int) -> Tuple[str, float]:
            occ = snapshots_list[idx_s].get("occupancy_weights") or {}
            if not occ:
                return "", 0.0
            best_m, best_w = max(occ.items(), key=lambda kv: float(kv[1]))
            return str(best_m), float(best_w)

        def _choose_neighbor(zones: List[Dict[str, Any]], idx: int) -> int:
            candidates = []
            cp_idx = zones[idx].get("coarse_parents") or []
            prim_idx = cp_idx[0] if cp_idx else ""
            for nb in (idx - 1, idx + 1):
                if 0 <= nb < len(zones):
                    cp_nb = zones[nb].get("coarse_parents") or []
                    prim_nb = cp_nb[0] if cp_nb else ""
                    primary_match = 1 if (prim_idx and prim_idx == prim_nb) else 0
                    shared = len(set(cp_idx) & set(cp_nb))
                    # Compare adjacent boundary snapshots rather than global max_inten
                    if nb < idx:
                        edge_self = zones[idx]["indices"][0]
                        edge_nb = zones[nb]["indices"][-1]
                    else:
                        edge_self = zones[idx]["indices"][-1]
                        edge_nb = zones[nb]["indices"][0]
                    drv_sim = _occ_cosine(edge_self, edge_nb)
                    i_self = float(snapshots_list[edge_self]["dominant_single_scent"].get("intensity_pct", 0.0))
                    i_nb = float(snapshots_list[edge_nb]["dominant_single_scent"].get("intensity_pct", 0.0))
                    boundary_inten_diff = abs(i_self - i_nb)
                    t_self = float(snapshots_list[edge_self].get("time_hours", 0.0))
                    t_nb = float(snapshots_list[edge_nb].get("time_hours", 0.0))
                    log_t_gap = abs(math.log1p(max(0.0, t_self)) - math.log1p(max(0.0, t_nb)))
                    # Detect physical base takeover: at t >= 8h, if a single molecule already holds >=50%
                    # occupancy and matches the Base anchor's dominant molecule with >=0.88 driver cosine,
                    # bind it to Base rather than stretching Heart into the drydown.
                    dom_self, w_self = _dom_mol(edge_self)
                    dom_nb, w_nb = _dom_mol(edge_nb)
                    base_takeover = 1 if (
                        nb > idx
                        and t_self >= 8.0
                        and dom_self
                        and dom_self == dom_nb
                        and w_self >= 0.50
                        and w_nb >= 0.55
                        and drv_sim >= 0.88
                    ) else 0
                    candidates.append((base_takeover, primary_match, shared, round(drv_sim, 4), -boundary_inten_diff, -log_t_gap, nb))
            candidates.sort(reverse=True)
            return candidates[0][-1]

        # Partition into contiguous active segments and faded segments
        segments: List[Tuple[bool, List[int]]] = []
        for idx, snap in enumerate(snapshots_list):
            faded = _is_faded(snap)
            if not segments or segments[-1][0] != faded:
                segments.append((faded, [idx]))
            else:
                segments[-1][1].append(idx)

        for faded, seg_indices in segments:
            if faded:
                continue
            zones = [_make_zone([idx]) for idx in seg_indices]
            zones = _merge_same_family_runs(zones)
            zones = _eliminate_ping_pongs(zones)

            # Absorb 1-step micro-slivers in opening transition (0 < t <= 0.5h) when redundant with an adjacent zone
            # (or when exceeding max_active_zones), while preserving genuine disjoint heart transitions (e.g. Gourmand bloom).
            t_seg_end = float(snapshots_list[seg_indices[-1]].get("time_hours", 0.0))
            if t_seg_end >= 1.5:
                changed = True
                while changed and len(zones) > 1:
                    changed = False
                    for i, z in enumerate(zones):
                        t_z = float(snapshots_list[z["indices"][0]].get("time_hours", 99.0))
                        if len(z["indices"]) == 1 and 0.0 < t_z <= 0.5:
                            nb = _choose_neighbor(zones, i)
                            z_cp = set(z["coarse_parents"])
                            nb_cp = set(zones[nb]["coarse_parents"])
                            # Keep 1-step heart transitions if they introduce a distinct new family and we're within zone budget
                            if not (z_cp & nb_cp) or (len(zones) <= max_active_zones and not (z_cp <= nb_cp)):
                                continue
                            merged_z = _merge_pair(z, zones[nb], left_first=(i < nb))
                            lo, hi = min(i, nb), max(i, nb)
                            zones[lo : hi + 1] = [merged_z]
                            zones = _merge_same_family_runs(zones)
                            zones = _eliminate_ping_pongs(zones)
                            changed = True
                            break

            # Hard cap at max_active_zones (Top / Heart / Base), protecting 0h Top and >=12h Base anchors
            while len(zones) > max_active_zones:
                def _shortness_key(i: int) -> Tuple[int, int, float, float, int]:
                    idxs = zones[i]["indices"]
                    t0 = float(snapshots_list[idxs[0]].get("time_hours", 0.0))
                    t1 = float(snapshots_list[idxs[-1]].get("time_hours", 0.0))
                    t_span = t1 - t0
                    is_anchor = 1 if ((i == 0 and t0 <= 0.01) or (i == len(zones) - 1 and t1 >= 12.0)) else 0
                    return (is_anchor, len(idxs), t_span, zones[i]["max_inten"], i)

                victim = min(range(len(zones)), key=_shortness_key)
                nb = _choose_neighbor(zones, victim)
                merged_z = _merge_pair(zones[victim], zones[nb], left_first=(victim < nb))
                lo, hi = min(victim, nb), max(victim, nb)
                zones[lo : hi + 1] = [merged_z]
                zones = _merge_same_family_runs(zones)
                zones = _eliminate_ping_pongs(zones)

            # Base takeover boundary refinement: if the trailing snapshot(s) of Heart (t >= 8h) are already
            # physically dominated (>=50% occupancy, >=0.88 driver cosine) by the Base anchor molecule,
            # shift the Base boundary earlier so Heart stays tight and Base starts at the true drydown takeover.
            if len(zones) >= 2:
                base_z = zones[-1]
                heart_z = zones[-2]
                base_dom, base_dom_w = _dom_mol(base_z["indices"][-1])
                if base_dom and base_dom_w >= 0.55:
                    while len(heart_z["indices"]) >= 2:
                        tail_idx = heart_z["indices"][-1]
                        prev_idx = heart_z["indices"][-2]
                        t_tail = float(snapshots_list[tail_idx].get("time_hours", 0.0))
                        dom_tail, w_tail = _dom_mol(tail_idx)
                        w_prev_base = float((snapshots_list[prev_idx].get("occupancy_weights") or {}).get(base_dom, 0.0))
                        sim_to_base = _occ_cosine(tail_idx, base_z["indices"][0])
                        if (
                            t_tail >= 8.0
                            and dom_tail == base_dom
                            and w_tail >= 0.50
                            and w_prev_base < 0.40
                            and sim_to_base >= 0.88
                        ):
                            heart_z["indices"].pop()
                            base_z["indices"].insert(0, tail_idx)
                            heart_z["max_inten"] = max(float(snapshots_list[i]["dominant_single_scent"].get("intensity_pct", 0.0)) for i in heart_z["indices"])
                            base_z["max_inten"] = max(float(snapshots_list[i]["dominant_single_scent"].get("intensity_pct", 0.0)) for i in base_z["indices"])
                            # Refresh Heart label from remaining snapshots
                            h_lbl, h_cp = _pick_best_label(heart_z["indices"])
                            heart_z["label"] = h_lbl
                            heart_z["coarse_parents"] = list(h_cp)
                        else:
                            break

            # Eliminate zero-width 1-point tail zones (e.g. "at 24h") at the end of a multi-zone active segment
            if len(zones) >= 2 and len(zones[-1]["indices"]) == 1:
                tail_z = zones[-1]
                prev_z = zones[-2]
                tail_idx = tail_z["indices"][0]
                tail_cp = set(tail_z["coarse_parents"])
                prev_cp = set(prev_z["coarse_parents"])
                introduces_new_family = bool(tail_cp - prev_cp)
                pulled_prev = False
                if introduces_new_family and len(prev_z["indices"]) >= 2:
                    cand_idx = prev_z["indices"][-1]
                    t_cand = float(snapshots_list[cand_idx].get("time_hours", 0.0))
                    dom_tail, _ = _dom_mol(tail_idx)
                    w_cand_dom = float((snapshots_list[cand_idx].get("occupancy_weights") or {}).get(dom_tail, 0.0)) if dom_tail else 0.0
                    sim_cand = _occ_cosine(cand_idx, tail_idx)
                    if t_cand >= 12.0 and (sim_cand >= 0.72 or w_cand_dom >= 0.25):
                        prev_z["indices"].pop()
                        tail_z["indices"].insert(0, cand_idx)
                        h_lbl, h_cp = _pick_best_label(prev_z["indices"])
                        prev_z["label"] = h_lbl
                        prev_z["coarse_parents"] = list(h_cp)
                        pulled_prev = True
                if not pulled_prev:
                    # Absorb 1-point tail cleanly into previous zone so no zero-width "at 24h" card appears
                    merged_tail = _merge_pair(tail_z, prev_z, left_first=False)
                    zones[-2:] = [merged_tail]

            # Write consolidated zone labels back onto snapshots (preserving raw unmerged labels for debug UI)
            for z in zones:
                for idx in z["indices"]:
                    ds = snapshots_list[idx]["dominant_single_scent"]
                    if "raw_smell_name" not in ds:
                        ds["raw_smell_name"] = ds["smell_name"]
                        ds["raw_coarse_parents"] = list(ds.get("coarse_parents") or [])
                    ds["smell_name"] = z["label"]
                    ds["coarse_parents"] = list(z["coarse_parents"])

        return snapshots_list

    @staticmethod
    def _format_phase_time(t_hr: float) -> str:
        if t_hr <= 0.001:
            return "0"
        if t_hr < 1.0 - 1e-6:
            return f"{int(round(t_hr * 60.0))}m"
        if abs(t_hr - round(t_hr)) < 0.05:
            return f"{int(round(t_hr))}h"
        return f"{t_hr:.1f}h"

    def extract_dynamic_phases(self, snapshots_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Derives dynamic Top / Heart / Base phase segments from the formula's actual
        perceptual transitions instead of hardcoded 0-2h / 2-8h / 8-24h windows.
        """
        if not snapshots_list:
            return []

        def _is_faded(snap: Dict[str, Any]) -> bool:
            ds = snap.get("dominant_single_scent", {})
            name = str(ds.get("smell_name", ""))
            return name.startswith("Faded") or float(ds.get("intensity_pct", 0.0)) <= 0.0

        runs: List[Dict[str, Any]] = []
        for idx, snap in enumerate(snapshots_list):
            ds = snap.get("dominant_single_scent", {})
            label = str(ds.get("smell_name", "Faded"))
            faded = _is_faded(snap)
            key = ("__FADED__" if faded else label, faded)
            if not runs or runs[-1]["key"] != key:
                runs.append({
                    "key": key,
                    "label": "Faded (Sub-threshold)" if faded else label,
                    "is_faded": faded,
                    "indices": [idx],
                })
            else:
                runs[-1]["indices"].append(idx)

        n_snaps = len(snapshots_list)
        for r_idx, r in enumerate(runs):
            i0 = r["indices"][0]
            i1 = r["indices"][-1]
            t_start = float(snapshots_list[i0].get("time_hours", 0.0))
            if r_idx + 1 < len(runs):
                next_i0 = runs[r_idx + 1]["indices"][0]
                t_end = float(snapshots_list[next_i0].get("time_hours", t_start))
            else:
                t_end = float(snapshots_list[i1].get("time_hours", t_start))
            r["t_start"] = round(t_start, 4)
            r["t_end"] = round(t_end, 4)
            if abs(t_end - t_start) < 1e-4:
                r["time_label"] = f"at {self._format_phase_time(t_start)}"
            else:
                r["time_label"] = f"{self._format_phase_time(t_start)}–{self._format_phase_time(t_end)}"

            # Consistent time-weighted intensity, range label, and label-aligned drivers across all phases
            snaps_in_run = [snapshots_list[i]["dominant_single_scent"] for i in r["indices"]]
            times_in_run = [float(snapshots_list[i].get("time_hours", 0.0)) for i in r["indices"]]
            intens_in_run = [float(d.get("intensity_pct", 0.0)) for d in snaps_in_run]

            # Build per-snapshot time-span weights inside [t_start, t_end]
            n_run = len(r["indices"])
            dt_weights: List[float] = []
            for k in range(n_run):
                left_t = t_start if k == 0 else 0.5 * (times_in_run[k - 1] + times_in_run[k])
                right_t = t_end if k == n_run - 1 else 0.5 * (times_in_run[k] + times_in_run[k + 1])
                dt_weights.append(max(0.05, right_t - left_t))

            if r["is_faded"]:
                inten_start = 0
                inten_end = 0
                inten_mean = 0
                inten_range_lbl = "0%"
                qual_str = "Faded"
                r["driver_molecules"] = []
                rep_ds = snaps_in_run[0]
            else:
                inten_start = int(round(intens_in_run[0]))
                inten_end = int(round(intens_in_run[-1]))
                tot_dt = sum(dt_weights)
                inten_mean = int(round(sum(w * v for w, v in zip(dt_weights, intens_in_run)) / max(1e-9, tot_dt)))
                inten_range_lbl = f"{inten_start}% → {inten_end}%" if abs(inten_start - inten_end) >= 8 else f"{inten_mean}%"
                if inten_mean >= 80:
                    qual_str = "Very Strong"
                elif inten_mean >= 60:
                    qual_str = "Strong"
                elif inten_mean >= 35:
                    qual_str = "Moderate"
                elif inten_mean >= 15:
                    qual_str = "Light"
                elif inten_mean > 0:
                    qual_str = "Barely There"
                else:
                    qual_str = "Faded"

                rep_ds = max(snaps_in_run, key=lambda d: float(d.get("intensity_pct", 0.0)))
                # Detect Base anchor molecule so late base build-up doesn't hijack Heart drivers
                base_anchor_mol = ""
                if len(runs) >= 2:
                    last_active_run = next((rr for rr in reversed(runs) if not rr["is_faded"]), None)
                    if last_active_run is not None and last_active_run is not r:
                        tail_occ = snapshots_list[last_active_run["indices"][-1]].get("occupancy_weights") or {}
                        if tail_occ:
                            bm, bw = max(tail_occ.items(), key=lambda kv: float(kv[1]))
                            if float(bw) >= 0.55:
                                base_anchor_mol = str(bm)

                # Log-time-weighted, label-consistent driver aggregation across snapshots in the phase
                phase_cp = set(rep_ds.get("coarse_parents") or [])
                # Related floral/rose equivalence so Rose molecules (e.g. Geraniol) align with Floral Heart
                if "Floral Heart Note" in phase_cp:
                    phase_cp.add("Rose / Rosy Note")
                agg_occ: Dict[str, float] = {}
                mean_occ_by_mol: Dict[str, float] = {}
                for k, idx_i in enumerate(r["indices"]):
                    snap_i = snapshots_list[idx_i]
                    ds_i = snap_i["dominant_single_scent"]
                    inten_i = max(1.0, float(ds_i.get("intensity_pct", 0.0)))
                    snap_drvs = set(ds_i.get("driver_molecules") or [])
                    mol_prim = ds_i.get("_mol_primary_coarse") or {}
                    occ_i = snap_i.get("occupancy_weights") or {}
                    left_t = t_start if k == 0 else 0.5 * (times_in_run[k - 1] + times_in_run[k])
                    right_t = t_end if k == n_run - 1 else 0.5 * (times_in_run[k] + times_in_run[k + 1])
                    w_time = max(0.25, math.log1p(max(0.0, right_t)) - math.log1p(max(0.0, left_t)))
                    for m_name, w_val in occ_i.items():
                        wv = float(w_val)
                        if wv > 0.0:
                            mean_occ_by_mol[m_name] = mean_occ_by_mol.get(m_name, 0.0) + wv / max(1, n_run)
                            # Check direct family alignment with the consolidated phase label
                            m_cset = set(mol_prim.get(m_name, []))
                            if m_cset and phase_cp:
                                family_match = bool(m_cset & phase_cp)
                                align_boost = 1.0 if family_match else (0.25 if m_name in snap_drvs else 0.08)
                            else:
                                align_boost = 1.0 if (not snap_drvs or m_name in snap_drvs) else 0.18
                            agg_occ[m_name] = agg_occ.get(m_name, 0.0) + w_time * inten_i * wv * align_boost
                if base_anchor_mol and base_anchor_mol in agg_occ and mean_occ_by_mol.get(base_anchor_mol, 0.0) < 0.15:
                    agg_occ[base_anchor_mol] *= 0.35
                if agg_occ:
                    tot_w = sum(agg_occ.values())
                    ranked = sorted(agg_occ.items(), key=lambda kv: kv[1], reverse=True)
                    top_drvs = [m for m, w in ranked[:3] if w / max(1e-9, tot_w) >= 0.10]
                    if not top_drvs:
                        top_drvs = [m for m, _ in ranked[:2]]
                    r["driver_molecules"] = top_drvs
                else:
                    r["driver_molecules"] = list(rep_ds.get("driver_molecules", []))

            r["intensity_pct"] = inten_mean
            r["intensity_start_pct"] = inten_start
            r["intensity_end_pct"] = inten_end
            r["intensity_mean_pct"] = inten_mean
            r["intensity_range_label"] = inten_range_lbl
            r["qualitative_strength"] = qual_str
            r["coarse_parents"] = list(rep_ds.get("coarse_parents", []))

        active_runs = [r for r in runs if not r["is_faded"]]
        faded_runs = [r for r in runs if r["is_faded"]]
        phases: List[Dict[str, Any]] = []

        if not active_runs:
            t0 = float(snapshots_list[0].get("time_hours", 0.0))
            t1 = float(snapshots_list[-1].get("time_hours", t0))
            phases.append({
                "role": "faded",
                "title": "Sub-threshold",
                "time_label": f"{self._format_phase_time(t0)}–{self._format_phase_time(t1)}",
                "t_start": t0,
                "t_end": t1,
                "smell_name": "Faded (Sub-threshold)",
                "qualitative_strength": "Faded",
                "intensity_pct": 0,
                "driver_molecules": [],
                "coarse_parents": [],
                "is_faded": True,
            })
            for snap in snapshots_list:
                ds = snap.get("dominant_single_scent")
                if isinstance(ds, dict):
                    ds.pop("_mol_primary_coarse", None)
            return phases

        if len(active_runs) == 1:
            r0 = active_runs[0]
            role = "top" if faded_runs else "monolith"
            title = "Top Notes" if faded_runs else "Steady Accord"
            phases.append({**r0, "role": role, "title": title, "smell_name": r0["label"]})
        elif len(active_runs) == 2:
            r0, r1 = active_runs[0], active_runs[1]
            phases.append({**r0, "role": "top", "title": "Top Notes", "smell_name": r0["label"]})
            second_title = "Heart Notes" if faded_runs and r1["t_end"] < 12.0 else "Heart & Base Notes"
            second_role = "heart" if faded_runs and r1["t_end"] < 12.0 else "base"
            phases.append({**r1, "role": second_role, "title": second_title, "smell_name": r1["label"]})
        else:
            r_top = active_runs[0]
            r_base = active_runs[-1]
            mid_runs = active_runs[1:-1]
            if len(mid_runs) == 1:
                r_mid = mid_runs[0]
                mid_label = r_mid["label"]
                mid_t0, mid_t1 = r_mid["t_start"], r_mid["t_end"]
                mid_inten = r_mid["intensity_pct"]
                mid_inten_start = r_mid["intensity_start_pct"]
                mid_inten_end = r_mid["intensity_end_pct"]
                mid_inten_range = r_mid["intensity_range_label"]
                mid_strength = r_mid["qualitative_strength"]
                mid_drv = r_mid["driver_molecules"]
                mid_cp = r_mid["coarse_parents"]
            else:
                mid_label = " → ".join(dict.fromkeys(m["label"] for m in mid_runs))
                mid_t0, mid_t1 = mid_runs[0]["t_start"], mid_runs[-1]["t_end"]
                best_m = max(mid_runs, key=lambda m: len(m["indices"]))
                mid_inten = best_m["intensity_pct"]
                mid_inten_start = mid_runs[0]["intensity_start_pct"]
                mid_inten_end = mid_runs[-1]["intensity_end_pct"]
                mid_inten_range = f"{mid_inten_start}% → {mid_inten_end}%" if abs(mid_inten_start - mid_inten_end) >= 8 else f"{mid_inten}%"
                mid_strength = best_m["qualitative_strength"]
                mid_drv = best_m["driver_molecules"]
                mid_cp = best_m["coarse_parents"]

            phases.append({**r_top, "role": "top", "title": "Top Notes", "smell_name": r_top["label"]})
            phases.append({
                "role": "heart",
                "title": "Heart Notes",
                "time_label": f"{self._format_phase_time(mid_t0)}–{self._format_phase_time(mid_t1)}",
                "t_start": mid_t0,
                "t_end": mid_t1,
                "smell_name": mid_label,
                "qualitative_strength": mid_strength,
                "intensity_pct": mid_inten,
                "intensity_start_pct": mid_inten_start,
                "intensity_end_pct": mid_inten_end,
                "intensity_mean_pct": mid_inten,
                "intensity_range_label": mid_inten_range,
                "driver_molecules": mid_drv,
                "coarse_parents": mid_cp,
                "is_faded": False,
            })
            phases.append({**r_base, "role": "base", "title": "Base Notes", "smell_name": r_base["label"]})

        if faded_runs:
            f_t0 = faded_runs[0]["t_start"]
            f_t1 = faded_runs[-1]["t_end"]
            phases.append({
                "role": "faded",
                "title": "Faded",
                "time_label": f"{self._format_phase_time(f_t0)}–{self._format_phase_time(f_t1)}",
                "t_start": f_t0,
                "t_end": f_t1,
                "smell_name": "Faded (Sub-threshold)",
                "qualitative_strength": "Sub-threshold",
                "intensity_pct": 0,
                "driver_molecules": [],
                "coarse_parents": [],
                "is_faded": True,
            })

        for snap in snapshots_list:
            ds = snap.get("dominant_single_scent")
            if isinstance(ds, dict):
                ds.pop("_mol_primary_coarse", None)

        return phases

    def _empirical_stats_for_centroid(self, centroid: torch.Tensor) -> Tuple[float, float, float, Optional[torch.Tensor]]:
        """
        Computes exact empirical background (mu_bg, sigma_bg, min_z_score) along centroid direction
        from non-benchmark Stage 2 training statistics without hardcoded defaults.
        """
        c = centroid.cpu().float()
        if self.bg_bank_fused is not None and c.numel() == self.bg_mean_fused.numel():
            bg_mean, bg_cov, bg_bank = self.bg_mean_fused, self.bg_cov_fused, self.bg_bank_fused
        else:
            bg_mean = self.bg_mean_64[: c.numel()]
            bg_cov = self.bg_cov_64[: c.numel(), : c.numel()]
            bg_bank = self.bg_bank_64[:, : c.numel()] if self.bg_bank_64 is not None else None

        mu_bg = float(torch.dot(bg_mean, c).item())
        sigma_bg = float(torch.sqrt(torch.clamp(c @ bg_cov @ c, min=1e-8)).item())

        if bg_bank is not None and bg_bank.numel() > 0:
            bg_sims = torch.mv(bg_bank, c).numpy()
            bg_z = (bg_sims - mu_bg) / (sigma_bg + 1e-6)
            min_z_score = float(np.quantile(bg_z, 0.80))
        else:
            min_z_score = 0.84
        return mu_bg, sigma_bg, min_z_score, bg_bank

    def _build_mixture_calibration(
        self,
        embs_tensor: torch.Tensor,
        centroid: torch.Tensor,
        mu_bg: float,
        sigma_bg: float,
        bg_bank: Optional[torch.Tensor],
        alpha: float = 0.10
    ) -> Tuple[np.ndarray, float]:
        """
        Split conformal calibration over variance-preserving multi-component dilutions
        (weights in [0.15, 0.25, 0.40, 0.65, 1.0]) with empirical non-benchmark background molecules.
        """
        c = centroid.cpu().float()
        embs = embs_tensor.cpu().float()

        if bg_bank is not None and bg_bank.size(0) > 0:
            rng = np.random.RandomState(42)
            weights = (0.15, 0.25, 0.40, 0.65, 1.0)
            n_repeats = 2
            idx_bg = rng.randint(0, bg_bank.size(0), size=embs.size(0) * len(weights) * n_repeats)
            mix_embs: List[torch.Tensor] = []
            k = 0
            for ex in embs:
                for w in weights:
                    for _ in range(n_repeats):
                        bg = bg_bank[int(idx_bg[k])]
                        k += 1
                        denom = math.sqrt(w * w + (1.0 - w) * (1.0 - w))
                        zm = F.normalize((w / denom) * ex + ((1.0 - w) / denom) * bg, p=2, dim=-1)
                        mix_embs.append(zm)
            cal_tensor = torch.stack(mix_embs, dim=0)
        else:
            cal_tensor = embs

        sims = torch.mv(cal_tensor, c).numpy()
        z_scores = (sims - mu_bg) / (sigma_bg + 1e-6)
        calib_scores = np.sort(-z_scores)

        n_cal = len(calib_scores)
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(calib_scores, q_level, method="higher"))
        return calib_scores, q_hat

    def register_user_tag(
        self,
        user_id: str,
        tag_name: str,
        exemplars: List[Union[str, Tuple[str, float, float], Dict[str, Any], torch.Tensor]],
        alpha: float = 0.10,
        description: str = "",
        blend_tolerance: float = 0.22,
        conformal_threshold: Optional[float] = None,
        exemplar_names: Optional[List[str]] = None
    ) -> TagPrototype:
        """
        Few-Shot Contrastive Tag Registration:
          1. Encodes 3-5 reference exemplars into whitened 64-D receptor manifold + unified readout.
          2. Computes normalized prototype centroid c_tag.
          3. Computes empirical (mu_bg, sigma_bg, min_z_score) from non-benchmark background.
          4. Calibrates finite-sample conformal quantile q_hat across multi-component dilutions.
        """
        user = self.get_or_create_user(user_id)
        encoded_exemplars: List[torch.Tensor] = []

        for ex in exemplars:
            if isinstance(ex, str):
                z = self.encode_single_molecule(ex, log10_c_mucus=-4.0, m_ox=0.0)
            elif isinstance(ex, tuple) and len(ex) == 3:
                smi, c, ox = ex
                z = self.encode_single_molecule(smi, log10_c_mucus=c, m_ox=ox)
            elif isinstance(ex, dict):
                smi = ex["smiles"]
                c = ex.get("log10_c", -4.0)
                ox = ex.get("m_ox", 0.0)
                z = self.encode_single_molecule(smi, log10_c_mucus=c, m_ox=ox)
            elif isinstance(ex, torch.Tensor):
                z = self.whiten_vector(ex.view(-1)).cpu()
            else:
                continue

            # Modulate by user receptor sensitivity in R^64, then project to unified readout
            z_user_64 = user.apply_receptor_sensitivity(z)
            z_eval = self.perceptual_readout(z_user_64)
            encoded_exemplars.append(z_eval)

        if not encoded_exemplars:
            raise ValueError(f"No valid exemplars provided for tag: '{tag_name}'")

        embs_tensor = torch.stack(encoded_exemplars, dim=0)
        raw_pos_centroid = F.normalize(embs_tensor.mean(dim=0), p=2, dim=-1)

        mu_bg, sigma_bg, min_z_score, bg_bank = self._empirical_stats_for_centroid(raw_pos_centroid)
        calib_scores, emp_q = self._build_mixture_calibration(
            embs_tensor=embs_tensor,
            centroid=raw_pos_centroid,
            mu_bg=mu_bg,
            sigma_bg=sigma_bg,
            bg_bank=bg_bank,
            alpha=alpha,
        )

        # Preserve explicit negative z-margin overrides if passed; ignore legacy 0..1 cosine radius
        q_hat = float(conformal_threshold) if (conformal_threshold is not None and conformal_threshold <= 0.0) else emp_q

        proto = user.register_tag(
            tag_name=tag_name,
            centroid=raw_pos_centroid,
            calibration_scores=calib_scores,
            q_hat=q_hat,
            alpha=alpha,
            mu_bg=mu_bg,
            sigma_bg=sigma_bg,
            min_z_score=min_z_score,
            raw_pos_centroid=raw_pos_centroid,
            exemplar_embeddings=embs_tensor,
            description=description,
            exemplar_names=exemplar_names
        )

        logger.info(
            f"Registered tag '{tag_name}' for user '{user_id}': Centroid in R^{raw_pos_centroid.numel()}, "
            f"q_hat={proto.q_hat:.4f}, bg_80%_z={min_z_score:.2f}."
        )
        return proto
