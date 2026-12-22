#!/usr/bin/env python3
"""
Unit & Physics Verification Tests for Time-Varying Environment Temperature Interpolation T(t).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3_stage1.physics.escape_ode import (
    EscapeODEEngine,
    normalize_temp_profile,
)
from v3_stage1.physics.unifac_activity import UNIFACActivityModel


def _sample_components():
    return [
        {
            "id": "Limonene",
            "smiles": "CC1=CCC(CC1)C(=C)C",
            "initial_fraction": 0.50,
            "mw": 136.23,
            "p_vap_mmhg": 1.54,
            "bp_celsius": 176.0,
            "abraham_a": 0.0,
            "abraham_b": 0.21,
            "dipole_debye": 0.6,
            "log_koa": 4.3,
            "fsg_vol": 165.0,
            "k_deg": 0.01,
        },
        {
            "id": "Linalool",
            "smiles": "CC(=CCCC(C)(C=C)O)C",
            "initial_fraction": 0.35,
            "mw": 154.25,
            "p_vap_mmhg": 0.16,
            "bp_celsius": 198.0,
            "abraham_a": 0.37,
            "abraham_b": 0.48,
            "dipole_debye": 1.7,
            "log_koa": 5.2,
            "fsg_vol": 182.0,
            "k_deg": 0.005,
        },
        {
            "id": "Coumarin",
            "smiles": "O=C1OC2=CC=CC=C2C=C1",
            "initial_fraction": 0.15,
            "mw": 146.14,
            "p_vap_mmhg": 0.00098,
            "bp_celsius": 301.0,
            "abraham_a": 0.0,
            "abraham_b": 0.46,
            "dipole_debye": 4.5,
            "log_koa": 7.5,
            "fsg_vol": 142.0,
            "k_deg": 0.001,
        },
    ]


class TestTemperatureInterpolation(unittest.TestCase):
    def test_schedule_interpolation_hold_start(self):
        sched = normalize_temp_profile(
            {
                "mode": "ramp",
                "t_start_hours": 10.0 / 60.0,
                "t_end_hours": 2.0,
                "temp_start_c": 30.0,
                "temp_end_c": 40.0,
                "before_mode": "hold_start",
            },
            substrate="blotter",
        )
        self.assertFalse(sched.is_constant)
        self.assertAlmostEqual(sched.temp_c_at(0.0), 30.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(10.0 / 60.0), 30.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(65.0 / 60.0), 35.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(2.0), 40.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(6.0), 40.0, places=9)

    def test_schedule_interpolation_baseline(self):
        sched = normalize_temp_profile(
            {
                "mode": "ramp",
                "t_start_min": 10.0,
                "t_end_hours": 2.0,
                "temp_start_c": 30.0,
                "temp_end_c": 40.0,
                "before_mode": "baseline",
            },
            substrate="blotter",
        )
        self.assertAlmostEqual(sched.temp_c_at(0.0), 25.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(5.0 / 60.0), 25.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(10.0 / 60.0), 30.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(65.0 / 60.0), 35.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(2.0), 40.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(4.0), 40.0, places=9)

    def test_schedule_multi_keyframe(self):
        sched = normalize_temp_profile(
            [
                {"t_hours": 0.0, "temp_c": 22.0},
                {"t_hours": 2.0, "temp_c": 38.0},
                {"t_hours": 6.0, "temp_c": 20.0},
            ]
        )
        self.assertAlmostEqual(sched.temp_c_at(0.0), 22.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(1.0), 30.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(2.0), 38.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(4.0), 29.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(6.0), 20.0, places=9)
        self.assertAlmostEqual(sched.temp_c_at(10.0), 20.0, places=9)

    def test_schedule_validation_errors(self):
        with self.assertRaises(ValueError):
            normalize_temp_profile(
                {
                    "mode": "ramp",
                    "t_start_hours": 3.0,
                    "t_end_hours": 1.0,
                    "temp_start_c": 30.0,
                    "temp_end_c": 40.0,
                }
            )
        with self.assertRaises(ValueError):
            normalize_temp_profile(
                {
                    "mode": "ramp",
                    "t_start_hours": -0.5,
                    "t_end_hours": 2.0,
                    "temp_start_c": 30.0,
                    "temp_end_c": 40.0,
                }
            )
        with self.assertRaises(ValueError):
            normalize_temp_profile(
                {
                    "mode": "ramp",
                    "t_start_hours": 0.0,
                    "t_end_hours": 2.0,
                    "temp_start_c": 30.0,
                    "temp_end_c": 95.0,
                }
            )
        with self.assertRaises(ValueError):
            normalize_temp_profile(
                {
                    "mode": "ramp",
                    "t_start_hours": 0.0,
                    "t_end_hours": 2.0,
                    "temp_start_c": -15.0,
                    "temp_end_c": 30.0,
                }
            )
        with self.assertRaises(ValueError):
            normalize_temp_profile([])
        with self.assertRaises(ValueError):
            normalize_temp_profile({"mode": "keyframes", "keyframes": []})

    def test_unifac_update_temperature_equivalence(self):
        smiles = ["CC1=CCC(CC1)C(=C)C", "CC(=CCCC(C)(C=C)O)C", "O=C1OC2=CC=CC=C2C=C1"]
        x = np.array([0.45, 0.35, 0.20], dtype=np.float64)

        m_updated = UNIFACActivityModel(smiles, temp_k=298.15)
        m_updated.update_temperature(313.15)
        m_fresh = UNIFACActivityModel(smiles, temp_k=313.15)

        g_upd = m_updated.compute_gammas(x)
        g_ref = m_fresh.compute_gammas(x)
        np.testing.assert_allclose(g_upd, g_ref, rtol=1e-12, atol=1e-12)

    def test_constant_profile_matches_scalar_temp(self):
        comps = _sample_components()
        eval_t = [0.0, 0.25, 1.0, 2.0, 8.0]
        eng_a = EscapeODEEngine()
        eng_b = EscapeODEEngine()

        res_scalar = eng_a.simulate_trajectory(
            comps, substrate="blotter", total_time_hours=8.0, eval_time_hours=eval_t, temp_celsius=30.0
        )
        res_prof = eng_b.simulate_trajectory(
            comps,
            substrate="blotter",
            total_time_hours=8.0,
            eval_time_hours=eval_t,
            temp_profile={"mode": "constant", "temp_c": 30.0},
        )

        for t in eval_t:
            s_a = res_scalar["snapshots"][t]
            s_b = res_prof["snapshots"][t]
            self.assertEqual(s_a["temp_celsius"], 30.0)
            self.assertEqual(s_b["temp_celsius"], 30.0)
            self.assertAlmostEqual(s_a["total_surface_mass_mg"], s_b["total_surface_mass_mg"], delta=1e-10)
            for c in comps:
                cid = c["id"]
                self.assertAlmostEqual(
                    s_a["components"][cid]["mass_remaining_mg"],
                    s_b["components"][cid]["mass_remaining_mg"],
                    delta=1e-10,
                )
                self.assertAlmostEqual(
                    s_a["components"][cid]["emission_rate_ug_s"],
                    s_b["components"][cid]["emission_rate_ug_s"],
                    delta=1e-10,
                )

    def test_c_segment_matches_python_fallback(self):
        comps = _sample_components()
        eval_t = [0.0, 10.0 / 60.0, 65.0 / 60.0, 2.0, 4.0, 8.0]
        ramp = {
            "mode": "ramp",
            "t_start_hours": 10.0 / 60.0,
            "t_end_hours": 2.0,
            "temp_start_c": 30.0,
            "temp_end_c": 40.0,
        }

        eng_c = EscapeODEEngine()
        res_c = eng_c.simulate_trajectory(
            comps, substrate="blotter", total_time_hours=8.0, eval_time_hours=eval_t, temp_profile=ramp
        )

        eng_py = EscapeODEEngine()
        with patch("v3_stage1.physics.escape_ode._get_ode_fast_lib", return_value=None):
            res_py = eng_py.simulate_trajectory(
                comps, substrate="blotter", total_time_hours=8.0, eval_time_hours=eval_t, temp_profile=ramp
            )

        for t in eval_t:
            sc = res_c["snapshots"][t]
            sp = res_py["snapshots"][t]
            self.assertAlmostEqual(sc["total_surface_mass_mg"], sp["total_surface_mass_mg"], delta=1e-9)
            self.assertAlmostEqual(sc["total_headspace_emission_ug_s"], sp["total_headspace_emission_ug_s"], delta=1e-9)
            for c in comps:
                cid = c["id"]
                self.assertAlmostEqual(
                    sc["components"][cid]["mass_remaining_mg"],
                    sp["components"][cid]["mass_remaining_mg"],
                    delta=1e-9,
                )
                self.assertAlmostEqual(
                    sc["components"][cid]["emission_rate_ug_s"],
                    sp["components"][cid]["emission_rate_ug_s"],
                    delta=1e-9,
                )

    def test_physical_bounds_and_warming_bloom(self):
        comps = _sample_components()
        eval_t = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
        ramp = {
            "mode": "ramp",
            "t_start_hours": 10.0 / 60.0,
            "t_end_hours": 2.0,
            "temp_start_c": 30.0,
            "temp_end_c": 40.0,
        }

        eng_30 = EscapeODEEngine()
        eng_ramp = EscapeODEEngine()
        eng_40 = EscapeODEEngine()

        r_30 = eng_30.simulate_trajectory(
            comps, substrate="blotter", total_time_hours=24.0, eval_time_hours=eval_t, temp_celsius=30.0
        )
        r_ramp = eng_ramp.simulate_trajectory(
            comps, substrate="blotter", total_time_hours=24.0, eval_time_hours=eval_t, temp_profile=ramp
        )
        r_40 = eng_40.simulate_trajectory(
            comps, substrate="blotter", total_time_hours=24.0, eval_time_hours=eval_t, temp_celsius=40.0
        )

        # Non-negative & monotonically non-increasing surface mass under ramp
        masses = [r_ramp["snapshots"][t]["total_surface_mass_mg"] for t in eval_t]
        self.assertTrue(all(m >= 0.0 for m in masses))
        self.assertTrue(all(masses[i] >= masses[i + 1] - 1e-9 for i in range(len(masses) - 1)))

        # Remaining mass at 2.0 h under 30->40C ramp lies strictly between constant 40C and constant 30C
        m2_40 = r_40["snapshots"][2.0]["total_surface_mass_mg"]
        m2_ramp = r_ramp["snapshots"][2.0]["total_surface_mass_mg"]
        m2_30 = r_30["snapshots"][2.0]["total_surface_mass_mg"]
        self.assertLess(m2_40, m2_ramp)
        self.assertLess(m2_ramp, m2_30)

        # Warming bloom on slower-evaporating heart/base accord (Linalool + Coumarin):
        # emission rate at 2.0 h under 30->40C ramp exceeds constant 30C
        heart_base = [
            {**comps[1], "initial_fraction": 0.50},
            {**comps[2], "initial_fraction": 0.50},
        ]
        hb_30 = EscapeODEEngine().simulate_trajectory(
            heart_base, substrate="blotter", total_time_hours=4.0, eval_time_hours=[0.0, 1.0, 2.0], temp_celsius=30.0
        )
        hb_ramp = EscapeODEEngine().simulate_trajectory(
            heart_base, substrate="blotter", total_time_hours=4.0, eval_time_hours=[0.0, 1.0, 2.0], temp_profile=ramp
        )
        self.assertGreater(
            hb_ramp["snapshots"][2.0]["total_headspace_emission_ug_s"],
            hb_30["snapshots"][2.0]["total_headspace_emission_ug_s"],
        )


if __name__ == "__main__":
    unittest.main()
