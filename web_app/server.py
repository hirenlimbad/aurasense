#!/usr/bin/env python3
"""
AuraSense Web Application Server
Decoupled Olfactory Intelligence Platform (Stages 1, 2, and 3)
Asynchronous REST API and Static Asset Server powered by aiohttp.web
"""

import sys
import os
import json
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List

from aiohttp import web

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import download_weights
from v3_stage1.physics.escape_ode import normalize_temp_profile
from v3_stage3.models.odour_thresholds import get_odor_detection_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AuraSenseServer")

# Lazy-loaded or pre-loaded engine reference
_ENGINE = None
_ENGINE_LOADING = False
_ENGINE_LOCK = threading.Lock()
_WEIGHTS_LOCK = threading.Lock()
_WEIGHTS_STATE: Dict[str, Any] = {
    "downloading": False,
    "error": None,
    "message": "",
    "repo_id": download_weights.DEFAULT_REPO_ID,
}


def get_weights_status() -> Dict[str, Any]:
    missing = download_weights.missing_files(PROJECT_ROOT)
    total = len(download_weights.REQUIRED_FILES)
    done = total - len(missing)
    with _WEIGHTS_LOCK:
        downloading = bool(_WEIGHTS_STATE["downloading"])
        error = _WEIGHTS_STATE["error"]
        message = _WEIGHTS_STATE["message"]
        repo_id = _WEIGHTS_STATE["repo_id"]
    ready = len(missing) == 0
    progress_pct = int(round((done / total) * 100)) if total else 100
    if not message:
        if ready:
            message = "All model weights are installed."
        elif downloading:
            message = f"Downloading model weights from {repo_id}..."
        else:
            message = f"Model weights required ({len(missing)}/{total} missing, ~737 MB)."
    return {
        "weights_ready": ready,
        "weights_downloading": downloading,
        "weights_missing_count": len(missing),
        "weights_total_count": total,
        "weights_progress_pct": progress_pct,
        "weights_error": error,
        "weights_message": message,
        "weights_repo_id": repo_id,
        "missing": missing,
    }


def _start_engine_load_bg() -> None:
    global _ENGINE_LOADING
    with _ENGINE_LOCK:
        if _ENGINE is not None or _ENGINE_LOADING:
            return
        _ENGINE_LOADING = True

    def _loader() -> None:
        global _ENGINE_LOADING
        try:
            get_engine()
        except Exception as exc:
            logger.exception("Failed to initialize ML engine: %s", exc)
        finally:
            with _ENGINE_LOCK:
                _ENGINE_LOADING = False

    threading.Thread(target=_loader, daemon=True, name="aurasense-engine-loader").start()


def _start_weights_download_bg(repo_id: str | None = None) -> Dict[str, Any]:
    status = get_weights_status()
    if status["weights_ready"]:
        _start_engine_load_bg()
        return status
    with _WEIGHTS_LOCK:
        if _WEIGHTS_STATE["downloading"]:
            return get_weights_status()
        target_repo = (repo_id or download_weights.DEFAULT_REPO_ID).strip() or download_weights.DEFAULT_REPO_ID
        _WEIGHTS_STATE["downloading"] = True
        _WEIGHTS_STATE["error"] = None
        _WEIGHTS_STATE["repo_id"] = target_repo
        _WEIGHTS_STATE["message"] = f"Connecting to Hugging Face ({target_repo})..."

    def _downloader() -> None:
        try:
            from huggingface_hub import snapshot_download
            missing = download_weights.missing_files(PROJECT_ROOT)
            with _WEIGHTS_LOCK:
                _WEIGHTS_STATE["message"] = f"Downloading {len(missing)} file(s) from {target_repo}..."
            logger.info("Downloading %d AuraSense file(s) from %s...", len(missing), target_repo)
            snapshot_download(
                repo_id=target_repo,
                local_dir=str(PROJECT_ROOT),
                allow_patterns=missing,
            )
            still_missing = download_weights.missing_files(PROJECT_ROOT)
            if still_missing:
                raise RuntimeError(f"Still missing {len(still_missing)} file(s) after download.")
            with _WEIGHTS_LOCK:
                _WEIGHTS_STATE["downloading"] = False
                _WEIGHTS_STATE["error"] = None
                _WEIGHTS_STATE["message"] = "Weights downloaded. Initializing ML engine..."
            logger.info("All AuraSense weights downloaded successfully. Starting ML engine...")
            _start_engine_load_bg()
        except Exception as exc:
            err_msg = str(exc)
            logger.error("Weight download failed: %s", err_msg)
            with _WEIGHTS_LOCK:
                _WEIGHTS_STATE["downloading"] = False
                _WEIGHTS_STATE["error"] = err_msg
                _WEIGHTS_STATE["message"] = f"Download failed: {err_msg}"

    threading.Thread(target=_downloader, daemon=True, name="aurasense-weight-downloader").start()
    return get_weights_status()

def get_engine():
    global _ENGINE
    if _ENGINE is None:
        logger.info("Initializing Stage 3 User Semantic Engine with frozen Stages 1 & 2...")
        from v3_stage3.models.user_semantic_engine import UserSemanticEngine
        _ENGINE = UserSemanticEngine(device="cpu")
        
        # Pre-register archetypal vocabularies
        # User A: Western Perfumer - 16 Canonical Calibrated Categories (Point 2)
        user_a = _ENGINE.get_or_create_user("western_perfumer", name="Western Analytical Perfumer")
        from benchmarks.calibrate_expanded_vocabulary import PERFUMER_CATEGORIES, REPRESENTATIVE_SMILES
        for cat, smis in REPRESENTATIVE_SMILES.items():
            desc = PERFUMER_CATEGORIES[cat]["description"]
            reps = PERFUMER_CATEGORIES[cat]["representative"]
            ox = 0.45 if "Oxid" in cat else 0.0
            _ENGINE.register_user_tag(
                user_id="western_perfumer",
                tag_name=cat,
                exemplars=[(s, -3.5, ox) for s in smis],
                exemplar_names=reps,
                blend_tolerance=0.20,
                description=desc
            )
        logger.info(f"Registered {len(user_a.custom_tags)} canonical calibrated perfumer prototypes into Western Perfumer.")

        # User B: Attar Connoisseur
        user_b = _ENGINE.get_or_create_user("attar_connoisseur", name="Traditional Attar Connoisseur")
        _ENGINE.register_user_tag(
            user_id="attar_connoisseur",
            tag_name="Nimbu Sharbat Zest",
            exemplars=[("CC1=CCC(CC1)C(=C)C", -2.5, 0.0), ("CC(=C)CCC=C(C)C=O", -2.5, 0.0)],
            exemplar_names=["Limonene", "Citral"],
            blend_tolerance=0.2000,
            description="Zesty green lemon sherbet opening"
        )
        _ENGINE.register_user_tag(
            user_id="attar_connoisseur",
            tag_name="Rooh-e-Gulab Freshness",
            exemplars=[("CC(=CCCC(C)(C=C)O)C", -4.0, 0.0), ("CC(=CCCC(=CCO)C)C", -4.0, 0.0)],
            exemplar_names=["Linalool", "Geraniol", "Citronellol"],
            blend_tolerance=0.2457,
            description="Dewy natural damask rose distillation"
        )
        _ENGINE.register_user_tag(
            user_id="attar_connoisseur",
            tag_name="Mithai / Kheer Sweetness",
            exemplars=[("O=C1OC2=CC=CC=C2C=C1", -5.5, 0.0), ("O=Cc1ccc(O)c(OC)c1", -5.5, 0.0)],
            exemplar_names=["Coumarin", "Vanillin"],
            blend_tolerance=0.2200,
            description="Warm cardamom-infused condensed milk"
        )

        # User C: Specific Anosmia Tester
        user_c = _ENGINE.get_or_create_user("user_c_anosmic", name="Tester C (Specific Anosmia to Coumarin/Tonka)")
        for tname, proto in user_a.custom_tags.items():
            user_c.custom_tags[tname] = proto
        user_c.set_anosmia(tag_name="Tonka / Coumarin Note", contrast_tag_name="Floral Heart Note", k_dims=16, attenuation=0.0)
        user_c.specific_anosmias = [{
            "molecule_name": "Coumarin / Tonka",
            "gene": "OR51M1 Variant",
            "effect": "Selective attenuation of coumarin-sensitive receptor dimensions"
        }]

        # Load Real Human Observers (Rockefeller / DREAM Olfaction Challenge, Keller et al., Science 2017)
        _ENGINE.load_real_observers()

        logger.info("Engine initialized with real DREAM observers and calibrated prototypes.")
    return _ENGINE


# -------------------------------------------------------------
# REST API Handlers
# -------------------------------------------------------------
async def handle_health(request: web.Request) -> web.Response:
    """Health check endpoint."""
    ws = get_weights_status()
    engine_ready = _ENGINE is not None
    if engine_ready:
        engine_stage = "Engine Ready"
    elif ws["weights_downloading"]:
        engine_stage = ws["weights_message"]
    elif not ws["weights_ready"]:
        engine_stage = ws["weights_message"]
    else:
        engine_stage = "Loading olfactory models..."
    return web.json_response({
        "status": "online",
        "system": "AuraSense Decoupled Olfactory Intelligence Platform",
        "version": "3.0",
        "engine_ready": engine_ready,
        "engine_stage": engine_stage,
        "stages": ["Stage 1 (Physics)", "Stage 2 (Sensory Manifold)", "Stage 3 (Conformal Semantics)"],
        "dataset": "Rockefeller / DREAM Olfaction Challenge (Keller et al., Science 2017)",
        **ws,
    })


async def handle_weights_status(request: web.Request) -> web.Response:
    """Returns pretrained weight installation and download progress status."""
    return web.json_response(get_weights_status())


async def handle_weights_download(request: web.Request) -> web.Response:
    """Starts downloading missing pretrained weights from Hugging Face in the background."""
    repo_id = None
    try:
        if request.can_read_body:
            body = await request.json()
            if isinstance(body, dict):
                repo_id = body.get("repo_id")
    except Exception:
        repo_id = None
    status = _start_weights_download_bg(repo_id=repo_id)
    return web.json_response(status)


async def handle_observers(request: web.Request) -> web.Response:
    """Returns available observers with empirical tags, demographics, and anosmias."""
    engine = get_engine()
    obs_list = []
    for uid, user in engine.users.items():
        obs_list.append({
            "observer_id": uid,
            "display_name": user.name,
            "demographics": getattr(user, "demographics", {}),
            "specific_anosmias": getattr(user, "specific_anosmias", []),
            "tags_count": len(user.custom_tags),
            "tag_names": list(user.custom_tags.keys())
        })
    return web.json_response({"status": "success", "observers": obs_list})


async def handle_trajectory(request: web.Request) -> web.Response:
    """
    Simulates a formula across a timeline and returns time-resolved
    occupancies, autoxidation kinetics, manifold vectors, and conformal tags.
    """
    try:
        body = await request.json()
        formula_data = body.get("formula", [])
        dynamic_timeline = bool(body.get("dynamic_timeline", False))
        time_points = body.get("time_points", [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
        substrate = body.get("substrate", "blotter")
        calibration_mode = body.get("calibration_mode", "multi_source")
        raw_observer_id = body.get("observer_id", "multi_source")

        CALIBRATION_PRESET_MAP = {
            "multi_source": "western_perfumer",
            "tgsc_substantivity": "western_perfumer",
            "dream_consensus": "dream_consensus_panel",
            "attar_natural": "attar_connoisseur",
        }
        if raw_observer_id in CALIBRATION_PRESET_MAP:
            calibration_mode = raw_observer_id
            observer_id = CALIBRATION_PRESET_MAP[raw_observer_id]
        else:
            observer_id = raw_observer_id

        include_specialists = bool(body.get("include_specialists", True))
        initial_envelope = body.get("initial_envelope", None)
        temp_celsius = body.get("temp_celsius", None)
        temp_profile_raw = body.get("temp_profile", None)
        try:
            temp_schedule = normalize_temp_profile(
                temp_profile=temp_profile_raw,
                temp_celsius=temp_celsius,
                substrate=substrate,
            )
            if temp_celsius is not None and not isinstance(temp_celsius, bool):
                temp_celsius = float(temp_celsius)
        except ValueError as ve:
            return web.json_response({"status": "error", "message": str(ve)}, status=400)

        engine = get_engine()

        # Build Stage 1/2 formula tuple: [(name, ratio, smiles)]
        formula_tuples = [(item["name"], float(item["ratio"]), item["smiles"]) for item in formula_data]

        if dynamic_timeline:
            time_points, axis_max_hours = engine.compute_dynamic_time_grid(
                formula=formula_tuples,
                substrate=substrate,
                temp_celsius=temp_celsius,
                temp_profile=temp_schedule,
            )
        else:
            axis_max_hours = max((float(t) for t in time_points), default=24.0)

        # Run Stage 1 & 2 Trajectory
        raw_traj = engine.encode_formula_trajectory(
            formula=formula_tuples,
            time_points_hours=time_points,
            substrate=substrate,
            temp_celsius=temp_celsius,
            temp_profile=temp_schedule,
        )

        # Get User Profile for Stage 3 Semantics
        user = engine.get_or_create_user(observer_id)

        trajectory_response = {}
        snapshots_list = []

        prev_tag_name = None
        max_intensity_envelope = float(initial_envelope) if initial_envelope is not None else None
        prev_flux = None
        prev_temp_c = None

        for t_hr in sorted(time_points):
            snap = raw_traj[t_hr]
            z_t = snap["z_manifold_norm"]
            comp_states = snap.get("component_physical_states", {})
            curr_flux = float(snap.get("total_headspace_emission_ug_s", 0.0))
            curr_temp_c = round(float(snap.get("temp_celsius", temp_schedule.temp_c_at(t_hr))), 2)
            warming_bloom = (
                not temp_schedule.is_constant
                and prev_temp_c is not None
                and curr_temp_c > prev_temp_c + 0.1
                and prev_flux is not None
                and curr_flux > prev_flux * 1.005
            )
            if (prev_flux is not None and curr_flux > prev_flux * 1.05) or warming_bloom:
                # Thermal bloom (rising emission flux): relax envelope so intensity can climb to peak
                max_intensity_envelope = None

            # Autoxidation percentage calculation
            avg_ox = sum(snap["autoxidation_levels"].values()) / max(1, len(snap["autoxidation_levels"]))
            autox_pct = round(avg_ox * 100.0, 2)

            # Predict deterministic single-scent winner with Weber-Fechner intensity & hysteresis
            single_scent = engine.predict_single_scent_at_t(
                snap=snap,
                user=user,
                prev_tag_name=prev_tag_name,
                max_intensity_envelope=max_intensity_envelope,
                autoxidation_pct=autox_pct,
                include_specialists=include_specialists,
            )
            prev_tag_name = single_scent.pop("_raw_tag", None)
            single_scent.pop("_score", None)
            max_intensity_envelope = single_scent["intensity_pct"]
            prev_flux = curr_flux
            prev_temp_c = curr_temp_c

            # Predict active conformal tags modulated by empirical ODTs + Pillar 2/4 v4 semantics
            tag_preds = user.predict_tags(
                z_t, 
                alpha=0.10, 
                physical_states=comp_states,
                autoxidation_pct=autox_pct,
                v4_comp_sem=snap.get("v4_component_semantics"),
                occupancy_weights=snap.get("occupancy_weights"),
            )

            # Task 1.1: Autoxidation Prerequisite Gate for "Oxidized Byproduct"
            # Require autoxidation_pct >= 5.0% for tag to be active in 90% conformal set
            if autox_pct < 5.0:
                tag_preds["active_tags"] = [t for t in tag_preds["active_tags"] if "oxid" not in t["tag_name"].lower()]
                for t in tag_preds["all_evaluated_tags"]:
                    if "oxid" in t["tag_name"].lower():
                        t["is_active"] = False
                        t["status_label"] = "INACTIVE"

            # Task 1.2: Sub-Threshold Dominant Vapor Guard
            # When global max_oav < 1.0 (all volatiles evaporated below detection threshold),
            # set dominant_component to "None (Sub-threshold)" rather than defaulting to static softmax winner
            global_max_oav = 0.0
            if comp_states:
                for c_name, c_data in comp_states.items():
                    log_c = c_data.get("mucus_log10_c", -12.0)
                    odt = get_odor_detection_threshold(c_name, smiles=c_data.get("smiles", ""))
                    c_oav = 10.0 ** (log_c - odt)
                    if c_oav > global_max_oav:
                        global_max_oav = c_oav
            else:
                global_max_oav = max((r.get("max_oav", 0.0) for r in tag_preds["all_evaluated_tags"]), default=0.0)

            if global_max_oav < 1.0:
                dom_name = "None (Sub-threshold)"
            else:
                dom_name = max(snap["occupancy_weights"].items(), key=lambda x: x[1])[0]

            snap_data = {
                "time_hours": float(t_hr),
                "temp_celsius": curr_temp_c,
                "occupancy_weights": snap["occupancy_weights"],
                "autoxidation_level": round(avg_ox, 4),
                "dominant_component": dom_name,
                "dominant_single_scent": single_scent,
                "mucus_log10_c": float(snap.get("total_mucus_log10_c", -4.0)),
                "total_surface_mass_mg": float(snap.get("total_surface_mass_mg", 0.0)),
                "total_headspace_emission_ug_s": float(snap.get("total_headspace_emission_ug_s", 0.0)),
                "component_physical_states": comp_states,
                "z_manifold": [round(float(x), 4) for x in z_t.tolist()[:64]],
                "active_tags": tag_preds["active_tags"],
                "all_evaluated_tags": tag_preds["all_evaluated_tags"],
                "eval_latency_ms": tag_preds["latency_ms"],
                "demographics": tag_preds.get("demographics", {}),
                "specific_anosmias": tag_preds.get("specific_anosmias", [])
            }

            # Register under multiple key variants so JavaScript lookup never fails
            trajectory_response[str(t_hr)] = snap_data
            trajectory_response[f"{float(t_hr):.2f}"] = snap_data
            trajectory_response[f"{float(t_hr):.1f}"] = snap_data
            if float(t_hr) == int(float(t_hr)):
                trajectory_response[str(int(float(t_hr)))] = snap_data
            snapshots_list.append(snap_data)

        engine.consolidate_scent_zones(snapshots_list, max_active_zones=3)
        phase_segments = engine.extract_dynamic_phases(snapshots_list)

        return web.json_response({
            "status": "success",
            "observer_id": observer_id,
            "calibration_mode": calibration_mode,
            "substrate": substrate,
            "temp_profile": temp_schedule.to_dict(),
            "demographics": getattr(user, "demographics", {}),
            "specific_anosmias": getattr(user, "specific_anosmias", []),
            "trajectory": trajectory_response,
            "snapshots": snapshots_list,
            "phase_segments": phase_segments,
            "time_points": [float(t) for t in sorted(time_points)],
            "axis_max_hours": float(axis_max_hours),
        })

    except Exception as e:
        logger.error(f"Error computing trajectory: {e}", exc_info=True)
        return web.json_response({"status": "error", "message": str(e)}, status=500)


KNOWN_SMILES_NAMES = {
    "CC1=CCC(CC1)C(=C)C": "Limonene",
    "CC(=CCCC(C)(C=C)O)C": "Linalool",
    "O=C1OC2=CC=CC=C2C=C1": "Coumarin",
    "CC(=C)CCC=C(C)C=O": "Citral",
    "CC(=CCCC(=CCO)C)C": "Geraniol",
    "O=Cc1ccc(O)c(OC)c1": "Vanillin",
    "COC1=C(C=CC(=C1)C=O)O": "Vanillin",
    "CC(=O)C1(C)CC(C)C2=C(CCC(C)(C)C2)C1": "Iso E Super",
    "CC1=C(C(CCC1)(C)C)C(=O)C": "Iso E Super",
    "COC(=O)CC1C(=O)CCCC1CCC": "Hedione",
    "COc1cc(ccc1O)CC=C": "Eugenol",
    "COC1=C(C=CC(=C1)CC=C)O": "Eugenol",
    "CC(=C)CCC=C(C)C=C": "Beta-Myrcene",
    "CC(CCCC(C)CCO)C": "Citronellol",
    "O=Cc1ccc2OCOc2c1": "Heliotropin",
    "CC(=O)OCC1=CC=CC=C1": "Benzyl Acetate",
    "OCCc1ccccc1": "2-Phenylethanol",
    "c1ccc2[nH]ccc2c1": "Indole",
    "CC1=CCC2CC1C2(C)C": "Alpha-Pinene",
    "CC(=CCCC(=CC=O)C)C": "Citral",
    "CC1=CCC(=CC1)C(C)C": "Gamma-Terpinene",
    "CCCCCCCC=O": "Octanal",
    "CC(C)CCOC(=O)C": "Isoamyl Acetate",
    "CC1CCCC2(C1(CCCC2)O)C": "Geosmin",
    "CC1(C2CCC(O1)(CC2)C)C": "Eucalyptol",
    "CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C": "Ambroxan"
}


def evaluate_single_test_case(
    test_data: dict,
    engine,
    default_substrate: str = "blotter",
    default_time_points: list = None,
    default_observers: list = None
) -> dict:
    """
    Evaluates a single formula/test case across time points and observers.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    if default_time_points is None:
        default_time_points = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
    if default_observers is None:
        default_observers = ["all"]

    test_id = test_data.get("test_id", "unnamed_test")
    description = test_data.get("description", "")
    substrate = test_data.get("substrate", default_substrate)
    time_points = test_data.get("time_points", default_time_points)
    observers_req = test_data.get("observers", default_observers)
    raw_formula = test_data.get("formula", test_data.get("components", []))

    if not raw_formula:
        raise ValueError(f"Test '{test_id}' has no molecules in 'formula'")

    parsed_components = []
    raw_amounts = []

    for idx, item in enumerate(raw_formula):
        if not isinstance(item, dict):
            raise ValueError(f"Test '{test_id}': Molecule {idx+1} is not a JSON object")

        smiles = item.get("smiles", "").strip()
        if not smiles:
            raise ValueError(f"Test '{test_id}': Molecule {idx+1} is missing 'smiles'")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Test '{test_id}': Invalid SMILES string: '{smiles}' at position {idx+1}")

        name = item.get("name")
        if not name or str(name).strip() == "":
            name = KNOWN_SMILES_NAMES.get(smiles, f"Molecule_{idx+1}_{Chem.rdMolDescriptors.CalcMolFormula(mol)}")

        amt = item.get("quantity_pct", item.get("percentage", item.get("pct", item.get("ratio", item.get("quantity", item.get("amount", 1.0))))))
        try:
            amt = float(amt)
        except (ValueError, TypeError):
            amt = 1.0

        raw_amounts.append(max(0.001, amt))
        parsed_components.append({
            "name": str(name),
            "smiles": smiles,
            "formula": Chem.rdMolDescriptors.CalcMolFormula(mol),
            "molecular_weight": round(Descriptors.ExactMolWt(mol), 2)
        })

    # Normalize ratios
    total_amt = sum(raw_amounts)
    for i, comp in enumerate(parsed_components):
        comp["ratio"] = round(raw_amounts[i] / total_amt, 4)
        comp["percentage"] = round((raw_amounts[i] / total_amt) * 100.0, 2)

    formula_tuples = [(c["name"], c["ratio"], c["smiles"]) for c in parsed_components]
    clean_time_points = sorted(list(set([round(float(t), 2) for t in time_points if float(t) >= 0.0])))
    if not clean_time_points:
        clean_time_points = [0.0, 0.25, 1.0, 4.0, 8.0, 12.0, 24.0]

    temp_celsius = test_data.get("temp_celsius", None)
    temp_profile_raw = test_data.get("temp_profile", None)
    temp_schedule = normalize_temp_profile(
        temp_profile=temp_profile_raw,
        temp_celsius=temp_celsius,
        substrate=substrate,
    )
    if temp_celsius is not None and not isinstance(temp_celsius, bool):
        temp_celsius = float(temp_celsius)

    raw_traj = engine.encode_formula_trajectory(
        formula=formula_tuples,
        time_points_hours=clean_time_points,
        substrate=substrate,
        temp_celsius=temp_celsius,
        temp_profile=temp_schedule,
    )

    if "all" in observers_req or not observers_req:
        target_observer_ids = list(engine.users.keys())
    else:
        target_observer_ids = [uid for uid in observers_req if uid in engine.users]
        if not target_observer_ids:
            target_observer_ids = list(engine.users.keys())
        elif test_data.get("include_perfumer_palette", True) and "western_perfumer" in engine.users and "western_perfumer" not in target_observer_ids:
            target_observer_ids = ["western_perfumer"] + target_observer_ids

    results_by_timestamp = {}
    observer_summaries = {uid: {"name": engine.users[uid].name, "timeline": {}} for uid in target_observer_ids}

    for t_hr in clean_time_points:
        snap = raw_traj[t_hr]
        z_t = snap["z_manifold_norm"]
        comp_states = snap.get("component_physical_states", {})
        avg_ox = sum(snap["autoxidation_levels"].values()) / max(1, len(snap["autoxidation_levels"]))
        autox_pct = round(avg_ox * 100.0, 2)

        # Task 1.2: Sub-threshold Dominant Vapor Guard
        global_max_oav = 0.0
        if comp_states:
            for c_name, c_data in comp_states.items():
                log_c = c_data.get("mucus_log10_c", -12.0)
                odt = get_odor_detection_threshold(c_name, smiles=c_data.get("smiles", ""))
                c_oav = 10.0 ** (log_c - odt)
                if c_oav > global_max_oav:
                    global_max_oav = c_oav
        if global_max_oav < 1.0:
            dom_name = "None (Sub-threshold)"
        else:
            dom_name = max(snap["occupancy_weights"].items(), key=lambda x: x[1])[0]

        t_key = f"{t_hr:.2f}"
        t_data = {
            "time_hours": t_hr,
            "biophysics": {
                "temp_celsius": round(float(snap.get("temp_celsius", temp_schedule.temp_c_at(t_hr))), 2),
                "total_mucus_log10_c": float(snap.get("total_mucus_log10_c", -4.0)),
                "total_headspace_flux_ug_s": float(snap.get("total_headspace_emission_ug_s", 0.0)),
                "total_surface_mass_mg": float(snap.get("total_surface_mass_mg", 0.0)),
                "autoxidation_pct": autox_pct,
                "dominant_component": dom_name,
                "vapor_occupancy_weights": snap["occupancy_weights"],
                "component_physical_states": comp_states
            },
            "z_manifold_64d": [round(float(x), 4) for x in z_t.tolist()[:64]],
            "observers": {}
        }

        for uid in target_observer_ids:
            user = engine.users[uid]
            tag_preds = user.predict_tags(
                z_t, 
                alpha=0.10, 
                physical_states=comp_states,
                autoxidation_pct=autox_pct
            )

            # Enforce autoxidation prerequisite gate on active tags
            if autox_pct < 5.0:
                tag_preds["active_tags"] = [t for t in tag_preds["active_tags"] if "oxid" not in t["tag_name"].lower()]
                for t in tag_preds["all_evaluated_tags"]:
                    if "oxid" in t["tag_name"].lower():
                        t["is_active"] = False
                        t["status_label"] = "INACTIVE"

            active_tag_names = [t["tag_name"] for t in tag_preds["active_tags"]]
            observer_summaries[uid]["timeline"][t_key] = active_tag_names

            t_data["observers"][uid] = {
                "observer_id": uid,
                "display_name": user.name,
                "demographics": getattr(user, "demographics", {}),
                "specific_anosmias": getattr(user, "specific_anosmias", []),
                "active_tags_count": len(tag_preds["active_tags"]),
                "active_tags": tag_preds["active_tags"],
                "all_evaluated_tags": tag_preds["all_evaluated_tags"]
            }

        results_by_timestamp[t_key] = t_data

    max_ox = max([d["biophysics"]["autoxidation_pct"] for d in results_by_timestamp.values()]) if results_by_timestamp else 0.0
    latest_t = clean_time_points[-1]
    latest_key = f"{latest_t:.2f}"
    dominant_drydown = results_by_timestamp.get(latest_key, {}).get("biophysics", {}).get("dominant_component", "")

    return {
        "test_id": test_id,
        "description": description,
        "status": "success",
        "substrate": substrate,
        "temp_profile": temp_schedule.to_dict(),
        "formula_input": parsed_components,
        "timestamps_evaluated_hours": clean_time_points,
        "observers_evaluated_count": len(target_observer_ids),
        "dominant_drydown_component": dominant_drydown,
        "max_autoxidation_pct": max_ox,
        "observer_matrix_summary": observer_summaries,
        "results_by_timestamp": results_by_timestamp
    }


async def handle_evaluate(request: web.Request) -> web.Response:
    """
    Evaluates arbitrary JSON formulas across all predefined human & perfumer observers.
    Accepts:
      1. Multi-Test Suite Array:
         [
           {"test_id": "test_1", "description": "...", "substrate": "skin", "formula": [...]},
           ...
         ]
      2. Multi-Test Suite Object:
         {"tests": [...], "substrate": "skin", "observers": [...]}
      3. Single Formula Object:
         {"formula": [...], "substrate": "blotter", "time_points": [...], "observers": [...]}
      4. Single Formula Array of Molecules:
         [{"smiles": "...", "quantity_pct": 50}, ...]
    """
    try:
        body = await request.json()
        engine = get_engine()

        is_multi_test = False
        test_items = []

        if isinstance(body, list):
            if len(body) > 0 and isinstance(body[0], dict) and ("formula" in body[0] or "components" in body[0]):
                is_multi_test = True
                test_items = body
            elif len(body) > 0 and isinstance(body[0], dict) and "smiles" in body[0]:
                is_multi_test = False
                test_items = [{"test_id": "custom_single_test", "formula": body, "substrate": "blotter"}]
            else:
                return web.json_response({
                    "status": "error",
                    "message": "Expected list of test cases with 'formula' array or list of molecules with 'smiles'"
                }, status=400)
        elif isinstance(body, dict):
            if "tests" in body and isinstance(body["tests"], list):
                is_multi_test = True
                default_sub = body.get("substrate", "blotter")
                default_obs = body.get("observers", ["all"])
                default_times = body.get("time_points", [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
                default_temp_c = body.get("temp_celsius", None)
                default_temp_prof = body.get("temp_profile", None)
                for t in body["tests"]:
                    t_copy = dict(t)
                    t_copy.setdefault("substrate", default_sub)
                    t_copy.setdefault("observers", default_obs)
                    t_copy.setdefault("time_points", default_times)
                    if default_temp_c is not None:
                        t_copy.setdefault("temp_celsius", default_temp_c)
                    if default_temp_prof is not None:
                        t_copy.setdefault("temp_profile", default_temp_prof)
                    test_items.append(t_copy)
            elif "formula" in body:
                f_val = body["formula"]
                if isinstance(f_val, list) and len(f_val) > 0 and isinstance(f_val[0], dict) and ("formula" in f_val[0] or "components" in f_val[0]):
                    is_multi_test = True
                    default_sub = body.get("substrate", "blotter")
                    default_obs = body.get("observers", ["all"])
                    default_times = body.get("time_points", [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
                    default_temp_c = body.get("temp_celsius", None)
                    default_temp_prof = body.get("temp_profile", None)
                    for t in f_val:
                        t_copy = dict(t)
                        t_copy.setdefault("substrate", default_sub)
                        t_copy.setdefault("observers", default_obs)
                        t_copy.setdefault("time_points", default_times)
                        if default_temp_c is not None:
                            t_copy.setdefault("temp_celsius", default_temp_c)
                        if default_temp_prof is not None:
                            t_copy.setdefault("temp_profile", default_temp_prof)
                        test_items.append(t_copy)
                else:
                    is_multi_test = False
                    test_items = [body]
            else:
                return web.json_response({
                    "status": "error",
                    "message": "JSON must contain 'formula' array or 'tests' array"
                }, status=400)
        else:
            return web.json_response({"status": "error", "message": "Expected JSON object or array"}, status=400)

        if is_multi_test:
            evaluated_tests = []
            suite_summary = []
            for idx, test_spec in enumerate(test_items):
                t_id = test_spec.get("test_id", f"test_{idx+1}")
                test_spec["test_id"] = t_id
                res = evaluate_single_test_case(test_spec, engine)
                evaluated_tests.append(res)
                suite_summary.append({
                    "test_id": res["test_id"],
                    "description": res["description"],
                    "substrate": res["substrate"],
                    "components_count": len(res["formula_input"]),
                    "components": [c["name"] for c in res["formula_input"]],
                    "dominant_drydown_component": res["dominant_drydown_component"],
                    "max_autoxidation_pct": res["max_autoxidation_pct"]
                })

            return web.json_response({
                "status": "success",
                "eval_type": "multi_test_suite",
                "total_tests": len(evaluated_tests),
                "suite_summary": suite_summary,
                "tests": evaluated_tests,
                "first_test_id": evaluated_tests[0]["test_id"] if evaluated_tests else None
            })
        else:
            single_res = evaluate_single_test_case(test_items[0], engine)
            single_res["eval_type"] = "Batch JSON Model Evaluation"
            return web.json_response(single_res)

    except ValueError as ve:
        return web.json_response({"status": "error", "message": str(ve)}, status=400)
    except Exception as e:
        logger.error(f"Error in batch evaluation: {e}", exc_info=True)
        return web.json_response({"status": "error", "message": str(e)}, status=500)


async def handle_validate_smiles(request: web.Request) -> web.Response:
    """Validates a SMILES string via RDKit and extracts physicochemical summary."""
    try:
        body = await request.json()
        smiles = str(body.get("smiles", "")).strip()
        if not smiles:
            return web.json_response({"valid": False, "message": "SMILES string is required."}, status=400)
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return web.json_response({"valid": False, "message": f"Invalid SMILES syntax: {smiles}"}, status=400)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        mw = round(float(Descriptors.MolWt(mol)), 2)
        mol_formula = rdMolDescriptors.CalcMolFormula(mol)
        engine = get_engine()
        props = engine.sim.featurize_single_molecule(can_smi)
        bp = float(props.get("bp_celsius", 220.0))
        suggested_tier = "top" if bp < 200.0 else ("heart" if bp < 265.0 else "base")
        return web.json_response({
            "valid": True,
            "canonical_smiles": can_smi,
            "mw": mw,
            "molecular_formula": mol_formula,
            "bp_celsius": round(bp, 1),
            "suggested_tier": suggested_tier,
        })
    except Exception as e:
        return web.json_response({"valid": False, "message": str(e)}, status=400)


async def handle_index(request: web.Request) -> web.Response:
    """Serves the main application SPA HTML."""
    static_dir = Path(__file__).resolve().parent / "static"
    index_file = static_dir / "index.html"
    if not index_file.exists():
        return web.Response(text="Index file not found", status=404)
    return web.FileResponse(
        index_file,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


def create_app() -> web.Application:
    """Builds and configures the aiohttp application."""
    async def _no_cache_static(request: web.Request, response: web.StreamResponse) -> None:
        if request.path == "/" or request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"

    async def _prewarm_engine(app: web.Application) -> None:
        if get_weights_status()["weights_ready"]:
            _start_engine_load_bg()
        else:
            logger.info(
                "Pretrained weights missing — starting UI in explore mode. "
                "Download via the UI button or POST /api/weights/download."
            )

    app = web.Application()
    app.on_startup.append(_prewarm_engine)
    app.on_response_prepare.append(_no_cache_static)
    
    # API Routes
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/weights/status", handle_weights_status)
    app.router.add_post("/api/weights/download", handle_weights_download)
    app.router.add_get("/api/observers", handle_observers)
    app.router.add_post("/api/validate-smiles", handle_validate_smiles)
    app.router.add_post("/api/trajectory", handle_trajectory)
    app.router.add_post("/api/evaluate", handle_evaluate)
    app.router.add_post("/api/batch-evaluate", handle_evaluate)

    # Static Assets & SPA Root
    static_dir = Path(__file__).resolve().parent / "static"
    app.router.add_get("/", handle_index)
    app.router.add_static("/static/", path=str(static_dir), name="static")

    return app


def main():
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "127.0.0.1")
    logger.info(f"Starting AuraSense Web Studio at http://{host}:{port}")
    app = create_app()
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    main()
