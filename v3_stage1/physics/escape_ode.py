"""
Step 2: Dynamic Surface-to-Air Escape ODE Engine (Model 2 / Milestone 1.3)
Simulates multi-component liquid evaporation from a porous smelling strip or skin.

Physical Units & Principles:
  - Concentration in gas phase at surface: C_gas = (P_partial / R*T) * MW  [g/m^3 == ug/cm^3]
  - Convective mass transfer coefficient: k_m (cm/s) modulated by FSG gas diffusivity
  - Porous Substrate Tortuosity & Diffusion Resistance: eta_porous ~ 0.08
  - Cellulose Hydrogen Bonding Retardation: Theta_cell = 1 + kappa_cell * (A + B)
  - Skin Stratum Corneum Lipid Partition: Theta_skin = 1 + kappa_skin * 10^(log_koa - 6.0)
  - Raoult's Law Fixative Mixture Interactions: dynamic mole fractions x_i(t) = n_i(t) / sum_j n_j(t)
"""

from __future__ import annotations

import math
import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

MIN_TEMP_C = -10.0
MAX_TEMP_C = 85.0
DEFAULT_SUBSTRATE_TEMP_C: Dict[str, float] = {
    "blotter": 25.0,
    "skin": 32.0,
    "glass": 25.0,
}


@dataclass(frozen=True)
class TemperatureSchedule:
    """Piecewise-linear environment temperature schedule T(t) in Celsius / Kelvin."""

    keyframes: Tuple[Tuple[float, float], ...]
    mode: str = "default"
    default_temp_c: float = 25.0

    @property
    def is_constant(self) -> bool:
        if len(self.keyframes) <= 1:
            return True
        temps = [tc for _, tc in self.keyframes]
        return (max(temps) - min(temps)) < 1e-6

    @property
    def constant_temp_c(self) -> float:
        return float(self.keyframes[0][1]) if self.keyframes else float(self.default_temp_c)

    def temp_c_at(self, t_hours: float) -> float:
        """Evaluates right-continuous piecewise-linear temperature (C) at t_hours."""
        if not self.keyframes:
            return float(self.default_temp_c)
        t = float(t_hours)
        if t < self.keyframes[0][0] - 1e-9:
            return float(self.keyframes[0][1])

        # Exact timestamp match uses the rightmost keyframe (supports step changes at t_k)
        exact_idx = None
        for idx, (tk, _) in enumerate(self.keyframes):
            if abs(t - tk) <= 1e-9:
                exact_idx = idx
        if exact_idx is not None:
            return float(self.keyframes[exact_idx][1])

        if t > self.keyframes[-1][0]:
            return float(self.keyframes[-1][1])

        for idx in range(len(self.keyframes) - 1):
            t0, tc0 = self.keyframes[idx]
            t1, tc1 = self.keyframes[idx + 1]
            if t0 < t < t1:
                if t1 - t0 <= 1e-12:
                    return float(tc1)
                frac = (t - t0) / (t1 - t0)
                return float(tc0 + (tc1 - tc0) * frac)

        return float(self.keyframes[-1][1])

    def temp_k_at(self, t_hours: float) -> float:
        return self.temp_c_at(t_hours) + 273.15

    def critical_times_hours(self) -> List[float]:
        """Returns keyframe timestamps >= 0 and midpoints of substantial ramp segments."""
        pts: List[float] = []
        for t_k, _ in self.keyframes:
            if t_k >= 0.0:
                pts.append(round(float(t_k), 6))
        for idx in range(len(self.keyframes) - 1):
            t0, tc0 = self.keyframes[idx]
            t1, tc1 = self.keyframes[idx + 1]
            if (t1 - t0) >= 0.25 and abs(tc1 - tc0) >= 0.5:
                pts.append(round(0.5 * (t0 + t1), 6))
        return sorted(set(pts))

    def cache_key(self) -> Tuple[Tuple[float, float], ...]:
        return tuple((round(float(t), 6), round(float(tc), 4)) for t, tc in self.keyframes)

    def to_dict(self) -> Dict[str, Any]:
        temps = [tc for _, tc in self.keyframes] if self.keyframes else [self.default_temp_c]
        return {
            "mode": self.mode,
            "is_constant": bool(self.is_constant),
            "default_temp_c": round(float(self.default_temp_c), 2),
            "min_temp_c": round(float(min(temps)), 2),
            "max_temp_c": round(float(max(temps)), 2),
            "keyframes": [
                {"t_hours": round(float(t), 6), "temp_c": round(float(tc), 2)}
                for t, tc in self.keyframes
            ],
        }


def _validate_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{label} must be a finite number, got {val!r}.")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {val!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {val!r}.")
    return num


def _validate_temp_c(val: Any, label: str) -> float:
    num = _validate_finite_float(val, label)
    if num < MIN_TEMP_C or num > MAX_TEMP_C:
        raise ValueError(
            f"{label} ({num:.2f} °C) must be between {MIN_TEMP_C:.1f} °C and {MAX_TEMP_C:.1f} °C."
        )
    return num


def _validate_time_hr(val: Any, label: str) -> float:
    num = _validate_finite_float(val, label)
    if num < 0.0:
        raise ValueError(f"{label} ({num}) must be >= 0.")
    return num


def _parse_keyframe_item(item: Any, idx: int) -> Tuple[float, float]:
    if isinstance(item, (tuple, list)) and len(item) == 2:
        t_hr = _validate_time_hr(item[0], f"keyframes[{idx}].t_hours")
        tc = _validate_temp_c(item[1], f"keyframes[{idx}].temp_c")
        return (t_hr, tc)
    if isinstance(item, dict):
        if "t_hours" in item:
            t_hr = _validate_time_hr(item["t_hours"], f"keyframes[{idx}].t_hours")
        elif "t_hr" in item:
            t_hr = _validate_time_hr(item["t_hr"], f"keyframes[{idx}].t_hr")
        elif "time_hours" in item:
            t_hr = _validate_time_hr(item["time_hours"], f"keyframes[{idx}].time_hours")
        elif "t" in item:
            t_hr = _validate_time_hr(item["t"], f"keyframes[{idx}].t")
        elif "t_min" in item:
            t_hr = _validate_time_hr(item["t_min"], f"keyframes[{idx}].t_min") / 60.0
        else:
            raise ValueError(f"keyframes[{idx}] is missing 't_hours' or 't_min'.")

        if "temp_c" in item:
            tc = _validate_temp_c(item["temp_c"], f"keyframes[{idx}].temp_c")
        elif "temp_celsius" in item:
            tc = _validate_temp_c(item["temp_celsius"], f"keyframes[{idx}].temp_celsius")
        elif "temp" in item:
            tc = _validate_temp_c(item["temp"], f"keyframes[{idx}].temp")
        else:
            raise ValueError(f"keyframes[{idx}] is missing 'temp_c'.")
        return (t_hr, tc)
    raise ValueError(f"keyframes[{idx}] must be a dict or (t_hours, temp_c) pair.")


def normalize_temp_profile(
    temp_profile: Optional[Any] = None,
    temp_celsius: Optional[float] = None,
    substrate: str = "blotter",
) -> TemperatureSchedule:
    """Normalizes temp_profile / temp_celsius / substrate defaults into a validated TemperatureSchedule."""
    default_c = float(DEFAULT_SUBSTRATE_TEMP_C.get(substrate, 25.0))

    if isinstance(temp_profile, TemperatureSchedule):
        return temp_profile
    if type(temp_profile).__name__ == "TemperatureSchedule" and hasattr(temp_profile, "keyframes"):
        return TemperatureSchedule(
            keyframes=tuple((float(t), float(tc)) for t, tc in temp_profile.keyframes),
            mode=str(getattr(temp_profile, "mode", "keyframes")),
            default_temp_c=float(getattr(temp_profile, "default_temp_c", default_c)),
        )

    if temp_profile is None:
        if temp_celsius is not None:
            tc = _validate_temp_c(temp_celsius, "temp_celsius")
            return TemperatureSchedule(keyframes=((0.0, tc),), mode="constant", default_temp_c=default_c)
        return TemperatureSchedule(keyframes=((0.0, default_c),), mode="default", default_temp_c=default_c)

    if isinstance(temp_profile, list):
        if len(temp_profile) == 0:
            raise ValueError("temp_profile keyframe list cannot be empty.")
        parsed = [_parse_keyframe_item(item, i) for i, item in enumerate(temp_profile)]
        parsed.sort(key=lambda pair: pair[0])
        mode = "constant" if len(parsed) == 1 else "keyframes"
        return TemperatureSchedule(keyframes=tuple(parsed), mode=mode, default_temp_c=default_c)

    if isinstance(temp_profile, dict):
        if "keyframes" in temp_profile and temp_profile["keyframes"] is not None:
            raw_kfs = temp_profile["keyframes"]
            if not isinstance(raw_kfs, list) or len(raw_kfs) == 0:
                raise ValueError("temp_profile.keyframes must be a non-empty list.")
            parsed = [_parse_keyframe_item(item, i) for i, item in enumerate(raw_kfs)]
            parsed.sort(key=lambda pair: pair[0])
            req_mode = str(temp_profile.get("mode", "keyframes"))
            if req_mode not in ("default", "constant", "ramp", "keyframes"):
                req_mode = "keyframes"
            return TemperatureSchedule(keyframes=tuple(parsed), mode=req_mode, default_temp_c=default_c)

        req_mode = temp_profile.get("mode")
        if req_mode == "default":
            return TemperatureSchedule(keyframes=((0.0, default_c),), mode="default", default_temp_c=default_c)

        has_ramp_keys = any(
            k in temp_profile
            for k in ("temp_start_c", "start_temp_c", "temp_start", "temp_end_c", "end_temp_c", "temp_end", "t_end_hours", "t_end_min", "t_y")
        )
        if req_mode == "constant" or (not has_ramp_keys and ("temp_c" in temp_profile or "temp_celsius" in temp_profile)):
            raw_tc = temp_profile.get("temp_c", temp_profile.get("temp_celsius"))
            tc = _validate_temp_c(raw_tc, "temp_profile.temp_c")
            return TemperatureSchedule(keyframes=((0.0, tc),), mode="constant", default_temp_c=default_c)

        # Ramp specification
        if "t_start_hours" in temp_profile:
            t_start = _validate_time_hr(temp_profile["t_start_hours"], "t_start_hours")
        elif "t_start_min" in temp_profile:
            t_start = _validate_time_hr(temp_profile["t_start_min"], "t_start_min") / 60.0
        elif "t_start" in temp_profile:
            t_start = _validate_time_hr(temp_profile["t_start"], "t_start")
        elif "t_x" in temp_profile:
            t_start = _validate_time_hr(temp_profile["t_x"], "t_x")
        else:
            t_start = 0.0

        if "t_end_hours" in temp_profile:
            t_end = _validate_time_hr(temp_profile["t_end_hours"], "t_end_hours")
        elif "t_end_min" in temp_profile:
            t_end = _validate_time_hr(temp_profile["t_end_min"], "t_end_min") / 60.0
        elif "t_end" in temp_profile:
            t_end = _validate_time_hr(temp_profile["t_end"], "t_end")
        elif "t_y" in temp_profile:
            t_end = _validate_time_hr(temp_profile["t_y"], "t_y")
        else:
            raise ValueError("Ramp temp_profile requires 't_end_hours' (or 't_end_min').")

        if t_end < t_start:
            raise ValueError(f"t_end ({t_end} h) must be >= t_start ({t_start} h).")

        raw_ts = temp_profile.get(
            "temp_start_c",
            temp_profile.get("start_temp_c", temp_profile.get("temp_start", temp_profile.get("temp_x"))),
        )
        raw_te = temp_profile.get(
            "temp_end_c",
            temp_profile.get("end_temp_c", temp_profile.get("temp_end", temp_profile.get("temp_y"))),
        )
        t_start_c = _validate_temp_c(raw_ts, "temp_start_c")
        t_end_c = _validate_temp_c(raw_te, "temp_end_c")

        before_mode = str(temp_profile.get("before_mode", "hold_start"))
        after_mode = str(temp_profile.get("after_mode", "hold_end"))
        if before_mode not in ("hold_start", "baseline"):
            raise ValueError(f"Invalid before_mode: {before_mode!r}. Expected 'hold_start' or 'baseline'.")
        if after_mode not in ("hold_end", "baseline"):
            raise ValueError(f"Invalid after_mode: {after_mode!r}. Expected 'hold_end' or 'baseline'.")

        kfs: List[Tuple[float, float]] = []
        if before_mode == "baseline" and t_start > 1e-6:
            kfs.append((0.0, default_c))
            kfs.append((t_start, default_c))
        if abs(t_end - t_start) <= 1e-9:
            kfs.append((t_start, t_end_c))
        else:
            kfs.append((t_start, t_start_c))
            kfs.append((t_end, t_end_c))
        if after_mode == "baseline":
            kfs.append((t_end, default_c))

        return TemperatureSchedule(keyframes=tuple(kfs), mode="ramp", default_temp_c=default_c)

    raise ValueError(f"Unsupported temp_profile type: {type(temp_profile).__name__}.")


def _build_temp_chunks(
    total_steps: int,
    dt_seconds: float,
    schedule: TemperatureSchedule,
    max_delta_c: float = 0.25,
) -> List[Tuple[int, int, float]]:
    """Splits steps 1..total_steps into isothermal chunks with <= max_delta_c drift per chunk."""
    if total_steps < 1:
        return []

    boundaries = {0, total_steps}
    for t_k, _ in schedule.keyframes:
        s = int(round((t_k * 3600.0) / dt_seconds))
        if 0 < s < total_steps:
            boundaries.add(s)

    sorted_bounds = sorted(boundaries)
    chunks: List[Tuple[int, int, float]] = []
    for idx in range(len(sorted_bounds) - 1):
        s0 = sorted_bounds[idx] + 1
        s1 = sorted_bounds[idx + 1]
        if s0 > s1:
            continue
        t_left_hr = ((s0 - 0.5) * dt_seconds) / 3600.0
        t_right_hr = ((s1 - 0.5) * dt_seconds) / 3600.0
        dt_c = abs(schedule.temp_c_at(t_right_hr) - schedule.temp_c_at(t_left_hr))
        count = s1 - s0 + 1
        n_sub = min(count, max(1, math.ceil(dt_c / max(1e-3, max_delta_c))))
        for sub_idx in range(n_sub):
            a = s0 + (sub_idx * count) // n_sub
            b = s0 + ((sub_idx + 1) * count) // n_sub - 1
            if a > b:
                continue
            t_mid_hr = (0.5 * ((a - 1) + b) * dt_seconds) / 3600.0
            chunks.append((a, b, schedule.temp_k_at(t_mid_hr)))

    return chunks


_ODE_FAST_LIB = None
_ODE_FAST_CHECKED = False


def _get_ode_fast_lib():
    global _ODE_FAST_LIB, _ODE_FAST_CHECKED
    if _ODE_FAST_CHECKED:
        return _ODE_FAST_LIB
    _ODE_FAST_CHECKED = True
    so_path = Path(__file__).resolve().parent / "_ode_fast.so"
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_int = ctypes.c_int
        c_d = ctypes.c_double
        lib.run_ode_loop.argtypes = [
            c_int, c_int, c_d,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_int,
            c_d, c_d,
            c_dp, c_dp, c_dp, c_dp, c_d,
            c_int, c_int, c_d, c_dp, c_d,
            c_int, c_dp, c_d, c_d, c_d,
            c_d, c_dp, c_dp,
            c_dp, c_d,
            c_int, c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_d,
            c_dp, c_dp, c_dp, c_dp,
        ]
        lib.run_ode_loop.restype = c_int
        if hasattr(lib, "run_ode_segment"):
            lib.run_ode_segment.argtypes = [
                c_int, c_int, c_int, c_d,
                c_dp, c_dp,
                c_dp, c_dp, c_dp, c_dp, c_dp, c_int,
                c_d, c_d,
                c_dp, c_dp, c_dp, c_dp, c_d,
                c_int, c_int, c_d, c_dp, c_d,
                c_int, c_dp, c_d, c_d, c_d,
                c_d, c_dp, c_dp,
                c_dp, c_d,
                c_int, c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_d,
                c_dp, c_dp, c_dp, c_dp,
            ]
            lib.run_ode_segment.restype = c_int
        _ODE_FAST_LIB = lib
    except Exception:
        _ODE_FAST_LIB = None
    return _ODE_FAST_LIB


class EscapeODEEngine:
    def __init__(
        self,
        strip_area_cm2: float = 11.0,        # Both sides of dipped smelling strip tip (~5.5 cm2 x 2)
        initial_volume_ul: float = 3.5,      # Thin capillary film retained on dipped smelling strip (~3.15 mg)
        ambient_temp_k: float = 298.15,      # 25 °C room temperature
        skin_temp_k: float = 305.15,         # 32 °C human skin temperature
        air_velocity_m_s: float = 0.075,     # Ambient indoor lab still air convective velocity (m/s)
        porous_matrix_eta: Optional[float] = None,     # Calibrated open-strip cellulose matrix transfer factor
        blotter_m_mono_scale: Optional[float] = None,  # Monolayer cellulose sorption fraction
        k_m_scale: Optional[float] = None,             # Global convective mass-transfer / air-velocity scale
        kappa_cellulose: float = 1.15,       # Hydrogen-bonding binding coefficient on cotton cellulose
        kappa_skin: float = 3.50             # Lipophilic stratum corneum lipid retention factor
    ):
        from pathlib import Path
        import json

        params_path = Path(__file__).resolve().parent / "strip_persistence_params.json"
        cal = {}
        if params_path.exists():
            try:
                cal = json.loads(params_path.read_text())
            except Exception:
                cal = {}

        self.strip_area_cm2 = strip_area_cm2
        self.initial_volume_ul = initial_volume_ul
        self.ambient_temp_k = ambient_temp_k
        self.skin_temp_k = skin_temp_k
        self.air_velocity_m_s = air_velocity_m_s
        self.porous_matrix_eta = float(porous_matrix_eta) if porous_matrix_eta is not None else float(cal.get("porous_matrix_eta", 0.78))
        self.blotter_m_mono_scale = float(blotter_m_mono_scale) if blotter_m_mono_scale is not None else float(cal.get("blotter_m_mono_scale", 0.09))
        self.k_m_scale = float(k_m_scale) if k_m_scale is not None else float(cal.get("k_m_scale", 1.0))
        self.kappa_cellulose = kappa_cellulose
        self.kappa_skin = kappa_skin
        self.R_gas = 8.314  # J / (mol * K)

    def compute_enthalpy_vaporization_j_mol(
        self,
        bp_celsius: float,
        temp_k: float,
        abraham_a: float = 0.0,
        abraham_b: float = 0.0,
        dipole_debye: float = 0.0,
        is_carboxylic_acid: bool = False,
    ) -> float:
        """
        Estimates molecule-specific enthalpy of vaporization Delta H_vap(T) in J/mol:
          1. Kistiakowsky boiling-point entropy: dS(Tb) = 36.6 + R * ln(Tb)
          2. Polar/hydrogen-bonding cohesive energy correction (H-bond donors/acceptors & dipole)
          3. Carboxylic acid cyclic H-bond dimerization enthalpy (+14.5 kJ/mol)
          4. Watson temperature scaling from Tb to T using Guldberg's rule (Tc ~ 1.48 * Tb)
        """
        t_b_k = max(300.0, float(bp_celsius) + 273.15)
        ds_kist = 36.6 + self.R_gas * math.log(t_b_k)
        # Note: boiling point Tb already reflects bulk cohesive polarity; add modest residual H-bond/dipole association
        dh_dimer = 14500.0 if is_carboxylic_acid else 0.0
        dh_tb = t_b_k * ds_kist + 1600.0 * max(0.0, float(abraham_a)) + 800.0 * max(0.0, float(abraham_b)) + 200.0 * abs(float(dipole_debye)) + dh_dimer

        t_c_k = max(t_b_k + 40.0, 1.48 * t_b_k)
        if temp_k < t_b_k and temp_k < 0.98 * t_c_k:
            num = max(0.02, 1.0 - temp_k / t_c_k)
            den = max(0.02, 1.0 - t_b_k / t_c_k)
            dh_t = dh_tb * ((num / den) ** 0.38)
        else:
            dh_t = dh_tb
        return float(max(22000.0, min(115000.0, dh_t)))

    def compute_boltzmann_escape_fraction(
        self,
        delta_h_vap_j_mol: float,
        temp_k: float,
        delta_h_ref_j_mol: float = 52000.0,
    ) -> float:
        """
        Maxwell-Boltzmann surface escape fraction relative to the volatile reference barrier:
          f_raw(T) = exp(-Delta H_vap / (R*T))
        Returns the Boltzmann-normalized escape probability in (0, 1] governing
        immediate flash-off vs sustained slow release over hours.
        """
        rt = self.R_gas * max(200.0, float(temp_k))
        exponent = -(float(delta_h_vap_j_mol) - float(delta_h_ref_j_mol)) / rt
        exponent = max(-25.0, min(25.0, exponent))
        ratio = math.exp(exponent)
        return float(ratio / (1.0 + ratio))

    def compute_temperature_scaled_vp(
        self,
        p_vap_25c_mmhg: float,
        bp_celsius: float,
        temp_k: float,
        delta_h_vap_j_mol: Optional[float] = None,
    ) -> float:
        """
        Clausius-Clapeyron scaling of pure vapor pressure from 25°C (298.15 K) to target temp,
        using molecule-specific H-bond/polar-corrected Delta H_vap when available.
        """
        if abs(temp_k - 298.15) < 0.1:
            return p_vap_25c_mmhg

        if delta_h_vap_j_mol is None:
            t_b_k = max(300.0, bp_celsius + 273.15)
            delta_h_vap_j_mol = 88.0 * t_b_k

        exponent = -(delta_h_vap_j_mol / self.R_gas) * (1.0 / temp_k - 1.0 / 298.15)
        exponent = max(-15.0, min(15.0, exponent))
        return float(p_vap_25c_mmhg * math.exp(exponent))

    def compute_gas_diffusivity_cm2_s(self, mw: float, fsg_vol: float, temp_k: float) -> float:
        """
        Fuller-Schettler-Giddings (FSG) binary diffusion coefficient in air (cm^2 / s).
        """
        m_air = 28.97
        v_air = 20.1
        m_ab = 2.0 / (1.0 / mw + 1.0 / m_air)
        vol_term = (v_air ** (1.0 / 3.0) + (fsg_vol ** (1.0 / 3.0))) ** 2
        d_ab = 0.00143 * (temp_k ** 1.75) / (1.0 * math.sqrt(m_ab) * vol_term)
        return float(max(0.01, min(0.30, d_ab)))

    def compute_substrate_retention(
        self,
        substrate: str,
        abraham_a: float,
        abraham_b: float,
        log_koa: float,
        delta_h_vap_j_mol: Optional[float] = None,
        temp_k: Optional[float] = None,
        is_carboxylic_acid: bool = False,
    ) -> float:
        """
        Computes the Boltzmann-activated desorption retardation factor Theta_substrate >= 1.0:
          Theta_sub(T) = exp(+Delta E_bind / (R * T))
        where Delta E_bind combines cellulose H-bonding / skin lipid solvation with excess Delta H_vap.
        """
        if substrate == "glass":
            return 1.0

        t_eval = float(temp_k) if temp_k is not None else (self.skin_temp_k if substrate == "skin" else self.ambient_temp_k)
        rt = self.R_gas * t_eval

        if substrate == "skin":
            # Calibrated stratum corneum lipid desorption barrier + H-bond donor penalty.
            # Note: log_koa already correlates inversely with log_vp, so keep e_lip moderate
            # to avoid double-counting vapor pressure on lipophilic heart/base fragrances.
            e_base = self.R_gas * self.skin_temp_k * math.log(max(1.0, self.kappa_skin))
            e_lip = max(-1000.0, min(2000.0, 600.0 * (log_koa - 5.5)))
            e_hb = 600.0 * max(0.0, abraham_a) + (2500.0 if is_carboxylic_acid else 0.0)
            return float(1.0 + math.exp((e_base + e_lip + e_hb) / rt))
        else:
            # Blotter cellulose fiber desorption barrier: dominated by H-bonding + acid binding,
            # with gentle dispersive well (avoiding double-counting Delta H_vap).
            total_hbond = max(0.0, abraham_a) + max(0.0, abraham_b)
            e_hb = 1950.0 * total_hbond * (self.kappa_cellulose / 1.15)
            e_disp = 0.010 * max(0.0, (delta_h_vap_j_mol or 42000.0) - 40000.0)
            e_acid = 5500.0 if is_carboxylic_acid else 0.0
            e_bind = min(9000.0 if is_carboxylic_acid else 5400.0, e_hb + e_disp + e_acid)
            return float(math.exp(e_bind / rt))

    def simulate_trajectory(
        self,
        components: List[Dict[str, Any]],
        substrate: str = "blotter",
        total_time_hours: float = 12.0,
        eval_time_hours: Optional[List[float]] = None,
        dt_seconds: float = 10.0,
        temp_celsius: Optional[float] = None,
        temp_profile: Optional[Any] = None,
        max_temp_delta_c: float = 0.25,
    ) -> Dict[str, Any]:
        if eval_time_hours is None:
            eval_time_hours = [5.0 / 60.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]

        schedule = normalize_temp_profile(
            temp_profile=temp_profile,
            temp_celsius=temp_celsius,
            substrate=substrate,
        )
        t0_k = schedule.temp_k_at(0.0)
        n_comp = len(components)

        # Total initial droplet mass: 3.5 uL * 0.90 mg/uL = 3.15 mg
        total_mass_0 = self.initial_volume_ul * 0.90  # mg
        masses = np.array([c["initial_fraction"] * total_mass_0 for c in components], dtype=np.float64)
        mws = np.array([c["mw"] for c in components], dtype=np.float64)

        is_acid = np.array([bool(c.get("is_carboxylic_acid", False)) for c in components], dtype=bool)
        init_fracs = np.array([float(c["initial_fraction"]) for c in components], dtype=np.float64)

        # Prausnitz-Yalkowsky solid fugacity rigidity flags (uses predicted mp_celsius when available,
        # and guards against falsely flagging flexible long-chain liquid alkanes like n-hexadecane)
        def _is_rigid_crystal(c: Dict[str, Any]) -> float:
            rot_b = int(c.get("rot_bonds", 0))
            rings = int(c.get("ring_count", 0))
            mp_c = c.get("mp_celsius")
            if mp_c is not None:
                is_solid_rt = float(mp_c) > 30.0
                is_rigid = (rot_b <= 8) or (rings >= 1) or (c.get("abraham_a", 0.0) >= 0.30)
                return 1.0 if (is_solid_rt and is_rigid) else 0.0
            return 1.0 if (
                c["bp_celsius"] > 250.0
                and (
                    c.get("abraham_a", 0.0) >= 0.30
                    or c.get("dipole_debye", 0.0) >= 2.8
                    or (c["mw"] >= 215.0 and c.get("fsp3", 0.5) >= 0.85 and rot_b <= 8)
                )
            ) else 0.0

        crystal_rigidity = np.array([_is_rigid_crystal(c) for c in components], dtype=np.float64)
        acid_dimer_mult = np.array([0.28 if bool(c.get("is_carboxylic_acid", False)) else 1.0 for c in components], dtype=np.float64)

        # Heavy low-volatility fixative indicator f_fix in [0, 1] for condensed-phase viscosity hindrance
        # in multi-component mixtures (zero effect on single-component simulations)
        log_vp_25 = np.array([math.log10(max(1e-10, float(c["p_vap_mmhg"]))) for c in components], dtype=np.float64)
        fix_mw_w = 1.0 / (1.0 + np.exp(-(mws - 165.0) / 18.0))
        fix_vp_w = 1.0 / (1.0 + np.exp(-(-2.2 - log_vp_25) / 0.45))
        fixative_weight = (fix_mw_w * fix_vp_w).astype(np.float64)
        alpha_fix = 1.80 if n_comp > 1 else 0.0

        # Substrate-specific convective transfer, surface area & 2-compartment sorption parameters
        is_porous = substrate != "glass"
        if substrate == "skin":
            eta_sub = 0.85
            area_cm2 = 18.0
            n_matrix_mmol = 0.0005      # Stratum corneum lipid matrix capacity (mmol)
            m_mono_scale = 0.08         # Fraction of initial mass in monolayer sorption regime
            beta_freundlich = 0.25      # Langmuir-Freundlich sub-monolayer desorption exponent
            bi_pore = 0.20              # Intra-stratum-corneum diffusive Biot factor
            tau_diff_sec = 14400.0      # 4h characteristic pore diffusion timescale
            tau_wick_sec = 90.0         # 1.5 min surface-to-stratum-corneum wicking timescale
            # Kasting & Saiyasombati (2003) Eq. 3: size-dependent dermal absorption k_abs ~ (MW/100)^(-2.7)
            k_dermal_sec = np.clip(2.2e-4 * ((mws / 100.0) ** (-2.7)), 2.0e-6, 6.0e-4)
            # Sub-saturation deposition depth (Kasting Case 1 vs Case 2, M_sat ~ 0.04 mg/cm2):
            # trace doses (< M_sat) rapidly enter the upper stratum corneum deposition layer
            # with effective flux proportional to concentration C/C_sat (dose-proportional Case 1).
            dose_mg_cm2 = total_mass_0 / max(1e-6, area_cm2)
            if dose_mg_cm2 < 0.04:
                sub_sat = max(1e-4, dose_mg_cm2 / 0.04)
                tau_wick_sec = tau_wick_sec * max(0.02, sub_sat)
                area_cm2 = area_cm2 * (sub_sat ** 0.87)
        elif substrate == "glass":
            eta_sub = 1.0
            area_cm2 = self.strip_area_cm2
            n_matrix_mmol = 0.0         # Non-porous inert glass: pure Raoult's-law liquid pool
            m_mono_scale = 0.0
            beta_freundlich = 0.0
            bi_pore = 0.0
            tau_diff_sec = 14400.0
            tau_wick_sec = 1e9
            k_dermal_sec = np.zeros(n_comp, dtype=np.float64)
        else:  # blotter
            eta_sub = self.porous_matrix_eta
            area_cm2 = self.strip_area_cm2
            n_matrix_mmol = 0.0005      # Porous cellulose fiber matrix capacity (mmol)
            m_mono_scale = self.blotter_m_mono_scale  # Monolayer cellulose binding fraction
            beta_freundlich = 0.18      # Gentler Freundlich desorption exponent (avoids 1.38 slow-tail stretch)
            bi_pore = 0.12              # Intra-fiber pore depletion Biot factor (bounded by slab thickness)
            tau_diff_sec = 14400.0      # 4h characteristic cellulose pore diffusion timescale
            tau_wick_sec = 3.0          # 3 s Washburn capillary imbibition into porous cellulose paper
            k_dermal_sec = np.zeros(n_comp, dtype=np.float64)

        steric_bulk = 1.0 / (1.0 + np.exp(-(mws - 205.0) / 18.0))
        steric_eff = np.where(is_acid, np.maximum(steric_bulk, 0.70), steric_bulk)
        steric_tort = np.where(is_acid, 1.0, 0.40 + 0.60 * steric_eff)

        # Condensed-phase chemical degradation rate per second (0.15x gas-phase OH radical rate)
        k_deg_sec = np.array([0.15 * c.get("k_deg", 0.0) / 3600.0 for c in components], dtype=np.float64)

        mmhg_to_pa = 133.322
        inv_mws = 1.0 / mws
        zero_n = np.zeros(n_comp, dtype=np.float64)
        has_crystal = bool(np.any(crystal_rigidity > 0.0))
        inv_total_mass_0 = 1.0 / max(1e-8, total_mass_0)
        inv_film_ref = 1.0 / max(1e-8, 0.05 * total_mass_0)
        tau_diff_inv = 1.0 / tau_diff_sec
        area_dt_1e3 = area_cm2 * 1e-3 * dt_seconds
        k_clear_dt = (k_deg_sec + k_dermal_sec) * dt_seconds
        init_moles = masses / mws
        x_init = init_moles / max(1e-12, float(np.sum(init_moles)))

        # Pillar 3: UNIFAC Functional-Group Activity Coefficient Model gamma_i(x(t), T)
        try:
            from unifac_activity import UNIFACActivityModel
        except ImportError:
            from v3_stage1.physics.unifac_activity import UNIFACActivityModel
        smiles_list = [str(c.get("smiles", "")) for c in components]
        unifac_model = UNIFACActivityModel(smiles_list, temp_k=t0_k) if (smiles_list and all(smiles_list)) else None

        def _compute_solid_fugacity_mod(x_comp: np.ndarray, mass_arr: np.ndarray, fug_clipped: np.ndarray) -> np.ndarray:
            bulk_mass_factor = np.clip((mass_arr / max(1e-8, total_mass_0) - 0.15) / 0.35, 0.0, 1.0)
            solid_ex = np.clip((x_comp - 0.45) / 0.55, 0.0, 1.0) * bulk_mass_factor * crystal_rigidity
            return (1.0 - solid_ex) + solid_ex * fug_clipped

        def _compute_thermal_arrays(temp_k: float) -> Dict[str, Any]:
            if unifac_model is not None:
                unifac_model.update_temperature(temp_k)

            dh_vap = np.array([
                self.compute_enthalpy_vaporization_j_mol(
                    c["bp_celsius"],
                    temp_k,
                    abraham_a=c.get("abraham_a", 0.0),
                    abraham_b=c.get("abraham_b", 0.0),
                    dipole_debye=c.get("dipole_debye", 0.0),
                    is_carboxylic_acid=bool(c.get("is_carboxylic_acid", False)),
                )
                for c in components
            ], dtype=np.float64)

            boltz_esc = np.array([
                self.compute_boltzmann_escape_fraction(dh, temp_k)
                for dh in dh_vap
            ], dtype=np.float64)

            t_m_est = np.array([
                max(temp_k, (float(c["mp_celsius"]) + 273.15) if c.get("mp_celsius") is not None else 0.62 * (c["bp_celsius"] + 273.15))
                for c in components
            ], dtype=np.float64)
            fug_solid = np.exp(-6.5 * np.maximum(0.0, (t_m_est / temp_k) - 1.0))
            fug_solid_clipped = np.clip(fug_solid, 0.50, 1.0)

            p_vap_sub = np.array([
                self.compute_temperature_scaled_vp(c["p_vap_mmhg"], c["bp_celsius"], temp_k, delta_h_vap_j_mol=dh)
                for c, dh in zip(components, dh_vap)
            ], dtype=np.float64) * acid_dimer_mult
            p_vap_pa_arr = p_vap_sub * mmhg_to_pa

            th_sub = np.array([
                self.compute_substrate_retention(
                    substrate, c["abraham_a"], c["abraham_b"], c["log_koa"],
                    delta_h_vap_j_mol=dh, temp_k=temp_k,
                    is_carboxylic_acid=bool(c.get("is_carboxylic_acid", False)),
                )
                for c, dh in zip(components, dh_vap)
            ], dtype=np.float64)

            d_airs_arr = np.array([
                self.compute_gas_diffusivity_cm2_s(c["mw"], c["fsg_vol"], temp_k)
                for c in components
            ], dtype=np.float64)

            rt_now = self.R_gas * temp_k
            eff_boltz_sorb = np.minimum(0.55, boltz_esc) if is_porous else boltz_esc
            vol_sorb_factor = (1.0 - eff_boltz_sorb) * (0.20 + 0.80 * steric_eff)
            m_mono_arr = (
                total_mass_0
                * m_mono_scale
                * (0.15 + 0.85 * init_fracs)
                * vol_sorb_factor
                * np.clip(0.45 + 0.18 * th_sub, 0.35, 2.50)
            )
            th_film = 1.0 + 0.15 * np.maximum(0.0, th_sub - 1.0)
            th_mat = 1.0 + np.maximum(0.0, th_sub - 1.0) * steric_tort
            if is_porous:
                k_ads = th_sub * (0.25 + 0.75 * steric_eff)
                mean_k_ads = max(1e-6, float(np.sum(init_fracs * k_ads)))
                rel_ads = np.clip(k_ads / mean_k_ads, 0.20, 1.80)
                k_wick_s = (1.0 / tau_wick_sec) * rel_ads
            else:
                k_wick_s = np.zeros(n_comp, dtype=np.float64)

            t_ref_amb = 295.15
            u_eff = self.air_velocity_m_s * ((temp_k / t_ref_amb) ** 1.5) * float(
                np.clip(1.0 + 2.2 * (temp_k - t_ref_amb) / t_ref_amb, 0.55, 1.85)
            )
            k_m_raw = 0.0700 * self.k_m_scale * ((d_airs_arr / 0.08) ** 0.67) * ((u_eff / 0.10) ** 0.50)
            # Pure Hertz-Knudsen thermal speed ceiling (no redundant Delta H_vap attenuation since
            # Clausius-Clapeyron P_vap(T) already carries the Boltzmann vaporization barrier)
            k_kinetic_boltz = 1.60 * np.sqrt((temp_k / 298.15) * (150.0 / np.maximum(30.0, mws)))
            k_m_bound = 1.0 / (1.0 / np.maximum(1e-6, k_m_raw) + 1.0 / np.maximum(1e-6, k_kinetic_boltz))
            k_m_eff = k_m_bound * eta_sub

            p_coeff = bi_pore * np.clip(0.65 + 0.12 * th_sub, 0.5, 2.0) * steric_tort if (is_porous and bi_pore > 0.0) else None

            return {
                "temp_k": float(temp_k),
                "delta_h_vap": dh_vap,
                "boltz_escape": boltz_esc,
                "fugacity_solid_clipped": fug_solid_clipped,
                "p_vap_subcooled": p_vap_sub,
                "p_vap_pa": p_vap_pa_arr,
                "theta_sub": th_sub,
                "inv_rt": 1.0 / rt_now,
                "inv_theta_film": 1.0 / th_film,
                "inv_theta_mat": 1.0 / th_mat,
                "m_mono": m_mono_arr,
                "k_wick_dt": 1.0 - np.exp(-k_wick_s * dt_seconds),
                "k_m_boundary": k_m_bound,
                "k_m_eff_0": k_m_eff,
                "pore_coeff": p_coeff,
                "dh_kj": np.round(dh_vap / 1000.0, 2),
                "boltz_r": np.round(boltz_esc, 5),
            }

        therm_0 = _compute_thermal_arrays(t0_k)

        # Smooth thermal boundary-layer bloom lag at t=0 when volatile carrier solvents are absent
        p_vap_init = therm_0["p_vap_subcooled"] * _compute_solid_fugacity_mod(
            x_init, masses, therm_0["fugacity_solid_clipped"]
        )
        log_vp_now = np.log10(np.maximum(1e-8, p_vap_init))
        vol_w = 1.0 / (1.0 + np.exp(-(log_vp_now + 1.80) / 0.18))
        solvent_top_frac = float(np.sum(init_fracs * vol_w))
        min_bloom = 0.50 + 0.50 * min(1.0, solvent_top_frac / 0.10) if is_porous else 1.0
        tau_bloom_sec = 60.0

        eval_time_hours = sorted(eval_time_hours)
        max_eval_hr = max(eval_time_hours) if eval_time_hours else 0.0
        total_steps = math.ceil((max(total_time_hours, max_eval_hr) * 3600.0) / dt_seconds) + 1
        time_points_sec = [h * 3600.0 for h in eval_time_hours]

        def record_snapshot(t_sec, surf_arr, mat_arr, f_surf, f_mat, eval_t_hr: Optional[float] = None):
            t_hr = t_sec / 3600.0
            m_arr = surf_arr + mat_arr
            total_m = max(1e-8, float(m_arr.sum()))
            moles = m_arr * inv_mws
            total_moles = max(1e-8, float(moles.sum()))
            x_liquid = moles / total_moles

            emission_ug_s = (f_surf + f_mat) * area_cm2  # ug / s
            total_emission = max(1e-9, float(emission_ug_s.sum()))
            y_headspace = emission_ug_s / total_emission

            if schedule.is_constant:
                snap_temp_k = t0_k
                snap_theta = therm_0["theta_sub"]
                snap_dh_kj = therm_0["dh_kj"]
                snap_boltz_r = therm_0["boltz_r"]
            else:
                snap_temp_k = schedule.temp_k_at(eval_t_hr if eval_t_hr is not None else t_hr)
                snap_dh = np.array([
                    self.compute_enthalpy_vaporization_j_mol(
                        c["bp_celsius"],
                        snap_temp_k,
                        abraham_a=c.get("abraham_a", 0.0),
                        abraham_b=c.get("abraham_b", 0.0),
                        dipole_debye=c.get("dipole_debye", 0.0),
                        is_carboxylic_acid=bool(c.get("is_carboxylic_acid", False)),
                    )
                    for c in components
                ], dtype=np.float64)
                snap_boltz = np.array([
                    self.compute_boltzmann_escape_fraction(dh, snap_temp_k)
                    for dh in snap_dh
                ], dtype=np.float64)
                snap_theta = np.array([
                    self.compute_substrate_retention(
                        substrate, c["abraham_a"], c["abraham_b"], c["log_koa"],
                        delta_h_vap_j_mol=dh, temp_k=snap_temp_k,
                        is_carboxylic_acid=bool(c.get("is_carboxylic_acid", False)),
                    )
                    for c, dh in zip(components, snap_dh)
                ], dtype=np.float64)
                snap_dh_kj = np.round(snap_dh / 1000.0, 2)
                snap_boltz_r = np.round(snap_boltz, 5)

            comp_states = {}
            for i, c in enumerate(components):
                comp_states[c["id"]] = {
                    "mass_remaining_mg": float(m_arr[i]),
                    "mass_fraction_surface": float(m_arr[i] / total_m),
                    "mole_fraction_surface": float(x_liquid[i]),
                    "emission_rate_ug_s": float(emission_ug_s[i]),
                    "headspace_mole_fraction": float(y_headspace[i]),
                    "headspace_log10_c_air": float(math.log10(max(1e-12, float(emission_ug_s[i])))),
                    "retention_factor": float(snap_theta[i]),
                    "delta_h_vap_kj_mol": float(snap_dh_kj[i]),
                    "boltzmann_escape_fraction": float(snap_boltz_r[i]),
                }

            return {
                "time_hours": float(t_hr),
                "temp_celsius": round(float(snap_temp_k - 273.15), 2),
                "temp_k": round(float(snap_temp_k), 2),
                "total_surface_mass_mg": float(total_m),
                "total_headspace_emission_ug_s": float(total_emission),
                "components": comp_states
            }

        def _reconstruct_from_hist(m_surf_h, m_mat_h, f_surf_h, f_mat_h):
            recs = {}
            recs[0.0] = record_snapshot(0.0, m_surf_h[0], m_mat_h[0], f_surf_h[0], f_mat_h[0], eval_t_hr=0.0)
            idx = 0
            while idx < len(time_points_sec) and time_points_sec[idx] <= 1e-9:
                idx += 1
            half_dt = dt_seconds / 2.0
            for step in range(1, total_steps + 1):
                curr_t = step * dt_seconds
                while idx < len(time_points_sec) and curr_t >= time_points_sec[idx] - half_dt:
                    t_hr_key = eval_time_hours[idx]
                    recs[t_hr_key] = record_snapshot(
                        curr_t, m_surf_h[step], m_mat_h[step], f_surf_h[step], f_mat_h[step], eval_t_hr=t_hr_key
                    )
                    idx += 1
                if idx >= len(time_points_sec):
                    break
            if idx < len(eval_time_hours):
                end_t = total_steps * dt_seconds
                while idx < len(eval_time_hours):
                    t_hr_key = eval_time_hours[idx]
                    recs[t_hr_key] = record_snapshot(
                        end_t, m_surf_h[total_steps], m_mat_h[total_steps], f_surf_h[total_steps], f_mat_h[total_steps], eval_t_hr=t_hr_key
                    )
                    idx += 1
            return {
                "substrate": substrate,
                "target_temp_k": float(t0_k),
                "temp_profile": schedule.to_dict(),
                "snapshots": recs
            }

        cache_key = (
            tuple((c.get("smiles", ""), c["id"], float(c["initial_fraction"]), float(c["mw"]), float(c["p_vap_mmhg"]), float(c["bp_celsius"])) for c in components),
            substrate,
            schedule.cache_key(),
            float(dt_seconds),
            round(float(max_temp_delta_c), 4),
        )
        ode_cache = getattr(self, "_ode_cache", None)
        if ode_cache is not None and ode_cache[0] == cache_key and ode_cache[1] >= total_steps:
            _, _, m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist = ode_cache
            return _reconstruct_from_hist(m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist)

        m_surf_hist = np.empty((total_steps + 1, n_comp), dtype=np.float64)
        m_mat_hist = np.empty((total_steps + 1, n_comp), dtype=np.float64)
        f_surf_hist = np.empty((total_steps + 1, n_comp), dtype=np.float64)
        f_mat_hist = np.empty((total_steps + 1, n_comp), dtype=np.float64)

        def compute_two_compartment_flux(
            t_sec: float,
            surf_arr: np.ndarray,
            mat_arr: np.ndarray,
            therm: Dict[str, Any],
        ) -> Tuple[np.ndarray, np.ndarray]:
            """
            2-Compartment Surface Film + Matrix Reservoir Fluxes (ug / (cm^2 * s)):
              - flux_surf: Fast Raoult + UNIFAC evaporation from outer liquid film (theta_film)
              - flux_mat : Matrix-diluted, Langmuir-Freundlich & Fickian pore-retarded desorption (theta_sub)
            """
            flux_surf = zero_n
            flux_mat = zero_n

            p_vap_pa_t = therm["p_vap_pa"]
            fug_clipped_t = therm["fugacity_solid_clipped"]
            inv_rt_t = therm["inv_rt"]
            inv_theta_film_t = therm["inv_theta_film"]
            inv_theta_mat_t = therm["inv_theta_mat"]
            k_m_boundary_t = therm["k_m_boundary"]
            k_m_eff_0_t = therm["k_m_eff_0"]
            m_mono_t = therm["m_mono"]
            pore_coeff_t = therm["pore_coeff"]

            surf_sum = float(surf_arr.sum())
            if surf_sum > 1e-8:
                moles_s = surf_arr * inv_mws
                liq_s = max(1e-12, float(moles_s.sum()))
                x_s = moles_s / liq_s
                gam_s = unifac_model.compute_gammas(x_s) if unifac_model is not None else np.ones(n_comp, dtype=np.float64)
                a_s = np.minimum(1.0, x_s * gam_s)
                p_vap_s_pa = p_vap_pa_t * _compute_solid_fugacity_mod(x_s, surf_arr, fug_clipped_t) if has_crystal else p_vap_pa_t
                c_s = (a_s * p_vap_s_pa * inv_theta_film_t * inv_rt_t) * mws
                flux_surf = k_m_boundary_t * c_s
                if substrate == "glass":
                    area_shrink = max(0.04, min(1.0, (surf_sum * inv_total_mass_0) ** 0.67))
                    flux_surf = flux_surf * area_shrink
                else:
                    film_frac = surf_sum * inv_film_ref
                    if film_frac < 1.0:
                        flux_surf = flux_surf * (max(0.0, film_frac) ** 0.67)
                if n_comp > 1 and alpha_fix > 0.0:
                    tot_fix_s = float(np.dot(surf_arr, fixative_weight))
                    w_fix_other_s = np.maximum(0.0, (tot_fix_s - surf_arr * fixative_weight) / surf_sum)
                    flux_surf = flux_surf / (1.0 + alpha_fix * w_fix_other_s)

            if is_porous:
                mat_sum = float(mat_arr.sum())
                if mat_sum > 1e-8:
                    moles_m = mat_arr * inv_mws
                    liq_m = max(1e-12, float(moles_m.sum()))
                    tot_m_mol = max(1e-9, liq_m + n_matrix_mmol)
                    x_m_liq = moles_m / liq_m
                    gam_m = unifac_model.compute_gammas(x_m_liq) if unifac_model is not None else np.ones(n_comp, dtype=np.float64)
                    a_m_eff = np.minimum(1.0, x_m_liq * gam_m) * (liq_m / tot_m_mol)
                    p_vap_m_pa = p_vap_pa_t * _compute_solid_fugacity_mod(x_m_liq, mat_arr, fug_clipped_t) if has_crystal else p_vap_pa_t

                    if beta_freundlich > 0.0:
                        f_sorb = np.where(
                            mat_arr > 1e-9,
                            (mat_arr / (mat_arr + m_mono_t + 1e-9)) ** beta_freundlich,
                            0.0,
                        )
                    else:
                        f_sorb = 1.0

                    if pore_coeff_t is not None and t_sec > 0.0:
                        sq_pore = math.sqrt(t_sec * tau_diff_inv)
                        pore_xi = sq_pore / (1.0 + sq_pore)
                        k_m_t = k_m_eff_0_t / (1.0 + pore_coeff_t * pore_xi)
                    else:
                        k_m_t = k_m_eff_0_t

                    c_m = (a_m_eff * f_sorb * p_vap_m_pa * inv_theta_mat_t * inv_rt_t) * mws
                    flux_mat = k_m_t * c_m
                    if n_comp > 1 and alpha_fix > 0.0:
                        tot_fix_m = float(np.dot(mat_arr, fixative_weight))
                        w_fix_other_m = np.maximum(0.0, (tot_fix_m - mat_arr * fixative_weight) / mat_sum)
                        flux_mat = flux_mat / (1.0 + alpha_fix * w_fix_other_m)

            if min_bloom < 0.999:
                bloom_mod = min_bloom + (1.0 - min_bloom) * (1.0 - math.exp(-t_sec / tau_bloom_sec))
                flux_surf = flux_surf * bloom_mod
                flux_mat = flux_mat * bloom_mod

            return flux_surf, flux_mat

        def _prepare_c_unifac_constants():
            has_unifac = 1 if unifac_model is not None else 0
            if has_unifac:
                try:
                    from unifac_activity import _Q_K as _UNIFAC_QK
                except ImportError:
                    from v3_stage1.physics.unifac_activity import _Q_K as _UNIFAC_QK
                return (
                    has_unifac,
                    int(unifac_model.nu.shape[1]),
                    np.ascontiguousarray(unifac_model.r_i, dtype=np.float64),
                    np.ascontiguousarray(unifac_model.q_i, dtype=np.float64),
                    np.ascontiguousarray(unifac_model.l_i, dtype=np.float64),
                    np.ascontiguousarray(unifac_model.nu, dtype=np.float64),
                    np.ascontiguousarray(_UNIFAC_QK, dtype=np.float64),
                    float(unifac_model.z),
                )
            return (has_unifac, 1, zero_n, zero_n, zero_n, zero_n, zero_n, 10.0)

        fast_lib = _get_ode_fast_lib()
        c_dp = ctypes.POINTER(ctypes.c_double)

        if schedule.is_constant:
            # Fast isothermal C path (unchanged behavior)
            if fast_lib is not None and n_comp <= 256:
                has_unifac, n_grp, r_i_c, q_i_c, l_i_c, nu_c, qk_c, unifac_z = _prepare_c_unifac_constants()
                if has_unifac:
                    psi_c = np.ascontiguousarray(unifac_model.psi, dtype=np.float64)
                    lgp_c = np.ascontiguousarray(unifac_model.ln_gamma_pure, dtype=np.float64)
                else:
                    psi_c = lgp_c = zero_n

                masses_c = np.ascontiguousarray(masses, dtype=np.float64)
                mws_c = np.ascontiguousarray(mws, dtype=np.float64)
                inv_mws_c = np.ascontiguousarray(inv_mws, dtype=np.float64)
                p_vap_pa_c = np.ascontiguousarray(therm_0["p_vap_pa"], dtype=np.float64)
                cryst_c = np.ascontiguousarray(crystal_rigidity, dtype=np.float64)
                fug_c = np.ascontiguousarray(therm_0["fugacity_solid_clipped"], dtype=np.float64)
                kmb_c = np.ascontiguousarray(therm_0["k_m_boundary"], dtype=np.float64)
                kme_c = np.ascontiguousarray(therm_0["k_m_eff_0"], dtype=np.float64)
                itf_c = np.ascontiguousarray(therm_0["inv_theta_film"], dtype=np.float64)
                itm_c = np.ascontiguousarray(therm_0["inv_theta_mat"], dtype=np.float64)
                m_mono_c = np.ascontiguousarray(therm_0["m_mono"], dtype=np.float64)
                pore_c = np.ascontiguousarray(therm_0["pore_coeff"], dtype=np.float64) if therm_0["pore_coeff"] is not None else zero_n
                kcd_c = np.ascontiguousarray(k_clear_dt, dtype=np.float64)
                kwd_c = np.ascontiguousarray(therm_0["k_wick_dt"], dtype=np.float64)
                fixw_c = np.ascontiguousarray(fixative_weight, dtype=np.float64)

                rc = fast_lib.run_ode_loop(
                    n_comp, total_steps, float(dt_seconds),
                    masses_c.ctypes.data_as(c_dp), mws_c.ctypes.data_as(c_dp), inv_mws_c.ctypes.data_as(c_dp),
                    p_vap_pa_c.ctypes.data_as(c_dp), cryst_c.ctypes.data_as(c_dp), fug_c.ctypes.data_as(c_dp),
                    1 if has_crystal else 0,
                    float(inv_total_mass_0), float(inv_film_ref),
                    kmb_c.ctypes.data_as(c_dp), kme_c.ctypes.data_as(c_dp),
                    itf_c.ctypes.data_as(c_dp), itm_c.ctypes.data_as(c_dp), float(therm_0["inv_rt"]),
                    1 if substrate == "glass" else 0, 1 if is_porous else 0,
                    float(n_matrix_mmol), m_mono_c.ctypes.data_as(c_dp), float(beta_freundlich),
                    1 if therm_0["pore_coeff"] is not None else 0, pore_c.ctypes.data_as(c_dp), float(tau_diff_inv),
                    float(min_bloom), float(tau_bloom_sec),
                    float(area_dt_1e3), kcd_c.ctypes.data_as(c_dp), kwd_c.ctypes.data_as(c_dp),
                    fixw_c.ctypes.data_as(c_dp), float(alpha_fix),
                    has_unifac, n_grp,
                    r_i_c.ctypes.data_as(c_dp), q_i_c.ctypes.data_as(c_dp), l_i_c.ctypes.data_as(c_dp),
                    nu_c.ctypes.data_as(c_dp), psi_c.ctypes.data_as(c_dp), lgp_c.ctypes.data_as(c_dp),
                    qk_c.ctypes.data_as(c_dp), unifac_z,
                    m_surf_hist.ctypes.data_as(c_dp), m_mat_hist.ctypes.data_as(c_dp),
                    f_surf_hist.ctypes.data_as(c_dp), f_mat_hist.ctypes.data_as(c_dp),
                )
                if rc == 0:
                    self._ode_cache = (cache_key, total_steps, m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist)
                    return _reconstruct_from_hist(m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist)

        # Segmented or pure-Python integration (handles both non-constant T(t) and isothermal fallback)
        m_surf = np.ascontiguousarray(masses.copy(), dtype=np.float64)
        m_mat = np.zeros(n_comp, dtype=np.float64)

        fs_0, fm_0 = compute_two_compartment_flux(0.0, m_surf, m_mat, therm_0)
        m_surf_hist[0] = m_surf
        m_mat_hist[0] = m_mat
        f_surf_hist[0] = fs_0
        f_mat_hist[0] = fm_0

        chunks = (
            [(1, total_steps, t0_k)]
            if schedule.is_constant
            else _build_temp_chunks(total_steps, dt_seconds, schedule, max_delta_c=float(max_temp_delta_c))
        )

        use_c_segment = (
            fast_lib is not None
            and hasattr(fast_lib, "run_ode_segment")
            and n_comp <= 256
        )
        if use_c_segment:
            has_unifac, n_grp, r_i_c, q_i_c, l_i_c, nu_c, qk_c, unifac_z = _prepare_c_unifac_constants()
            mws_c = np.ascontiguousarray(mws, dtype=np.float64)
            inv_mws_c = np.ascontiguousarray(inv_mws, dtype=np.float64)
            cryst_c = np.ascontiguousarray(crystal_rigidity, dtype=np.float64)
            kcd_c = np.ascontiguousarray(k_clear_dt, dtype=np.float64)
            fixw_c = np.ascontiguousarray(fixative_weight, dtype=np.float64)

        for s_start, s_end, t_mid_k in chunks:
            if s_end < s_start:
                continue
            therm_seg = therm_0 if abs(t_mid_k - t0_k) < 1e-6 else _compute_thermal_arrays(t_mid_k)

            if use_c_segment:
                if has_unifac:
                    psi_c = np.ascontiguousarray(unifac_model.psi, dtype=np.float64)
                    lgp_c = np.ascontiguousarray(unifac_model.ln_gamma_pure, dtype=np.float64)
                else:
                    psi_c = lgp_c = zero_n

                p_vap_pa_c = np.ascontiguousarray(therm_seg["p_vap_pa"], dtype=np.float64)
                fug_c = np.ascontiguousarray(therm_seg["fugacity_solid_clipped"], dtype=np.float64)
                kmb_c = np.ascontiguousarray(therm_seg["k_m_boundary"], dtype=np.float64)
                kme_c = np.ascontiguousarray(therm_seg["k_m_eff_0"], dtype=np.float64)
                itf_c = np.ascontiguousarray(therm_seg["inv_theta_film"], dtype=np.float64)
                itm_c = np.ascontiguousarray(therm_seg["inv_theta_mat"], dtype=np.float64)
                m_mono_c = np.ascontiguousarray(therm_seg["m_mono"], dtype=np.float64)
                pore_c = np.ascontiguousarray(therm_seg["pore_coeff"], dtype=np.float64) if therm_seg["pore_coeff"] is not None else zero_n
                kwd_c = np.ascontiguousarray(therm_seg["k_wick_dt"], dtype=np.float64)

                rc = fast_lib.run_ode_segment(
                    n_comp, int(s_start), int(s_end), float(dt_seconds),
                    m_surf.ctypes.data_as(c_dp), m_mat.ctypes.data_as(c_dp),
                    mws_c.ctypes.data_as(c_dp), inv_mws_c.ctypes.data_as(c_dp),
                    p_vap_pa_c.ctypes.data_as(c_dp), cryst_c.ctypes.data_as(c_dp), fug_c.ctypes.data_as(c_dp),
                    1 if has_crystal else 0,
                    float(inv_total_mass_0), float(inv_film_ref),
                    kmb_c.ctypes.data_as(c_dp), kme_c.ctypes.data_as(c_dp),
                    itf_c.ctypes.data_as(c_dp), itm_c.ctypes.data_as(c_dp), float(therm_seg["inv_rt"]),
                    1 if substrate == "glass" else 0, 1 if is_porous else 0,
                    float(n_matrix_mmol), m_mono_c.ctypes.data_as(c_dp), float(beta_freundlich),
                    1 if therm_seg["pore_coeff"] is not None else 0, pore_c.ctypes.data_as(c_dp), float(tau_diff_inv),
                    float(min_bloom), float(tau_bloom_sec),
                    float(area_dt_1e3), kcd_c.ctypes.data_as(c_dp), kwd_c.ctypes.data_as(c_dp),
                    fixw_c.ctypes.data_as(c_dp), float(alpha_fix),
                    has_unifac, n_grp,
                    r_i_c.ctypes.data_as(c_dp), q_i_c.ctypes.data_as(c_dp), l_i_c.ctypes.data_as(c_dp),
                    nu_c.ctypes.data_as(c_dp), psi_c.ctypes.data_as(c_dp), lgp_c.ctypes.data_as(c_dp),
                    qk_c.ctypes.data_as(c_dp), unifac_z,
                    m_surf_hist.ctypes.data_as(c_dp), m_mat_hist.ctypes.data_as(c_dp),
                    f_surf_hist.ctypes.data_as(c_dp), f_mat_hist.ctypes.data_as(c_dp),
                )
                if rc == 0:
                    continue

            k_wick_dt_seg = therm_seg["k_wick_dt"]
            for step in range(s_start, s_end + 1):
                curr_time_sec = step * dt_seconds
                total_mass = float(m_surf.sum() + m_mat.sum())
                if total_mass > 1e-6:
                    f_surf, f_mat = compute_two_compartment_flux(curr_time_sec, m_surf, m_mat, therm_seg)

                    dm_evap_s = f_surf * area_dt_1e3
                    dm_evap_m = f_mat * area_dt_1e3
                    dm_wick = m_surf * k_wick_dt_seg if is_porous else zero_n

                    dm_deg_s = m_surf * k_clear_dt
                    dm_deg_m = m_mat * k_clear_dt

                    tot_s_out = dm_evap_s + dm_wick + dm_deg_s
                    scale_s = np.where(tot_s_out > m_surf, m_surf / np.maximum(1e-12, tot_s_out), 1.0)
                    dm_wick_actual = dm_wick * scale_s
                    m_surf = np.maximum(0.0, m_surf - tot_s_out * scale_s)

                    m_mat_mid = m_mat + dm_wick_actual
                    tot_m_out = dm_evap_m + dm_deg_m
                    scale_m = np.where(tot_m_out > m_mat_mid, m_mat_mid / np.maximum(1e-12, tot_m_out), 1.0)
                    m_mat = np.maximum(0.0, m_mat_mid - tot_m_out * scale_m)
                else:
                    f_surf = zero_n
                    f_mat = zero_n
                    m_surf = zero_n
                    m_mat = zero_n

                m_surf_hist[step] = m_surf
                m_mat_hist[step] = m_mat
                f_surf_hist[step] = f_surf
                f_mat_hist[step] = f_mat

        self._ode_cache = (cache_key, total_steps, m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist)
        return _reconstruct_from_hist(m_surf_hist, m_mat_hist, f_surf_hist, f_mat_hist)
