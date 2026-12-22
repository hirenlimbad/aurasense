#!/usr/bin/env python3
"""
Integration test suite for AuraSense Web Application
Verifies server initialization, REST API endpoints, theme tokens, and simulation outputs.
"""

import sys
import json
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aiohttp.test_utils import AioHTTPTestCase, unittest_run_loop
from web_app.server import create_app


class TestAuraSenseWebApp(AioHTTPTestCase):

    async def get_application(self):
        return create_app()

    def test_theme_specifications_in_css(self):
        """Verifies that style.css strictly contains the user's exact theme specifications."""
        css_path = PROJECT_ROOT / "web_app" / "static" / "css" / "style.css"
        self.assertTrue(css_path.exists(), "style.css must exist")
        content = css_path.read_text(encoding="utf-8")

        # Required Light Theme Tokens
        self.assertIn('--background: #f8fafc;', content)
        self.assertIn('--foreground: #0f172a;', content)
        self.assertIn('--accent: #4f46e5;', content)
        self.assertIn('--accent-foreground: #ffffff;', content)
        self.assertIn('--muted: #e2e8f0;', content)
        self.assertIn('--muted-foreground: #475569;', content)
        self.assertIn('--border: #cbd5e1;', content)

        # Required Dark Theme Tokens
        self.assertIn('--background: #2f2f2f;', content)
        self.assertIn('--foreground: #ebe5e1;', content)
        self.assertIn('--accent: #ee781e;', content)
        self.assertIn('--accent-foreground: #1a1a1a;', content)
        self.assertIn('--muted: #4f4b44;', content)
        self.assertIn('--muted-foreground: #ddbfa7;', content)
        self.assertIn('--border: #6f5648;', content)
        print("✅ CSS Theme Specifications Verified: Light and Dark tokens match perfectly.")

    @unittest_run_loop
    async def test_health_endpoint(self):
        """Tests /api/health."""
        resp = await self.client.request("GET", "/api/health")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["version"], "3.0")
        print("✅ /api/health Endpoint Verified.")

    @unittest_run_loop
    async def test_index_html(self):
        """Tests that root / serves index.html."""
        resp = await self.client.request("GET", "/")
        self.assertEqual(resp.status, 200)
        text = await resp.text()
        self.assertIn("AuraSense Studio", text)
        self.assertIn('data-theme="light"', text)
        print("✅ Root / HTML Serving Verified.")

    @unittest_run_loop
    async def test_trajectory_simulation_api(self):
        """Tests /api/trajectory with Chypre formula across 24 hours."""
        payload = {
            "formula": [
                {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "ratio": 0.50},
                {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.35},
                {"name": "Coumarin", "smiles": "O=C1OC2=CC=CC=C2C=C1", "ratio": 0.15}
            ],
            "time_points": [0.25, 4.0, 24.0],
            "substrate": "blotter",
            "observer_id": "western_perfumer"
        }

        resp = await self.client.request("POST", "/api/trajectory", json=payload)
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("trajectory", data)

        traj = data["trajectory"]
        self.assertIn("0.25", traj)
        self.assertIn("24.0", traj)

        # Check that Citrus Top is active at 0.25h
        snap_025 = traj["0.25"]
        active_tags_025 = [t["tag_name"] for t in snap_025["active_tags"]]
        self.assertIn("Citrus Top Note", active_tags_025)
        self.assertNotIn("Tonka Base Note", active_tags_025)

        # Check that Tonka emerges at 24h
        snap_24 = traj["24.0"]
        active_tags_24 = [t["tag_name"] for t in snap_24["active_tags"]]
        self.assertIn("Tonka Base Note", active_tags_24)

        print("✅ /api/trajectory Simulation API Verified: Dynamic top -> base shift confirmed.")

    @unittest_run_loop
    async def test_real_dream_observers_api(self):
        """Tests that real Rockefeller / DREAM human observers are loaded and evaluated."""
        # 1. Test GET /api/observers
        resp = await self.client.request("GET", "/api/observers")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "success")

        obs_ids = [o["observer_id"] for o in data["observers"]]
        self.assertIn("dream_consensus_panel", obs_ids)
        self.assertIn("dream_subject_01", obs_ids)
        self.assertIn("dream_subject_12", obs_ids)
        self.assertIn("dream_subject_29", obs_ids)
        self.assertIn("dream_subject_37", obs_ids)

        sub1 = next(o for o in data["observers"] if o["observer_id"] == "dream_subject_01")
        self.assertEqual(sub1["demographics"]["age"], 45)
        self.assertTrue(len(sub1["specific_anosmias"]) > 0, "Subject 1 must have documented empirical anosmias")
        print("✅ GET /api/observers Verified: Real DREAM human cohort metadata present.")

        # 2. Test POST /api/trajectory with Subject 1
        payload = {
            "formula": [
                {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "ratio": 0.60},
                {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.40}
            ],
            "time_points": [0.25, 4.0],
            "substrate": "blotter",
            "observer_id": "dream_subject_01"
        }
        resp = await self.client.request("POST", "/api/trajectory", json=payload)
        self.assertEqual(resp.status, 200)
        d_out = await resp.json()
        self.assertEqual(d_out["status"], "success")
        self.assertEqual(d_out["demographics"]["age"], 45)
        self.assertIn("Floral (Flower)", [t["tag_name"] for t in d_out["trajectory"]["0.25"]["all_evaluated_tags"]])
        print("✅ Real DREAM Observer Trajectory Evaluation Verified: Empirical split-conformal sets returned.")

    @unittest_run_loop
    async def test_batch_evaluate_api(self):
        """Tests the new Batch JSON Formula Evaluation endpoint across all observers & timestamps."""
        batch_payload = {
            "formula": [
                {"smiles": "CC1=CCC(CC1)C(=C)C", "quantity_pct": 50, "name": "Limonene"},
                {"smiles": "CC(=CCCC(C)(C=C)O)C", "quantity_pct": 35, "name": "Linalool"},
                {"smiles": "O=C1OC2=CC=CC=C2C=C1", "quantity_pct": 15, "name": "Coumarin"}
            ],
            "substrate": "blotter",
            "time_points": [0.25, 4.0, 24.0]
        }
        resp = await self.client.request("POST", "/api/evaluate", json=batch_payload)
        self.assertEqual(resp.status, 200)
        data = await resp.json()

        self.assertEqual(data["status"], "success")
        self.assertEqual(data["observers_evaluated_count"], 9)
        self.assertEqual(len(data["timestamps_evaluated_hours"]), 3)
        self.assertIn("observer_matrix_summary", data)
        self.assertIn("results_by_timestamp", data)

        # Check Western Perfumer drydown progression in batch matrix
        matrix = data["observer_matrix_summary"]
        self.assertIn("Citrus Top Note", matrix["western_perfumer"]["timeline"]["0.25"])
        self.assertIn("Floral Heart Note", matrix["western_perfumer"]["timeline"]["24.00"])
        self.assertIn("Tonka Base Note", matrix["western_perfumer"]["timeline"]["24.00"])

        # Also test raw array format
        raw_arr = [
            {"smiles": "CC1=CCC(CC1)C(=C)C", "quantity_pct": 60},
            {"smiles": "CC(=CCCC(C)(C=C)O)C", "quantity_pct": 40}
        ]
        resp2 = await self.client.request("POST", "/api/evaluate", json=raw_arr)
        self.assertEqual(resp2.status, 200)
        d2 = await resp2.json()
        self.assertEqual(d2["status"], "success")
        self.assertEqual(len(d2["formula_input"]), 2)
        print("✅ /api/evaluate Batch JSON Formula Evaluation Verified across 9 observers & timestamps.")

    @unittest_run_loop
    async def test_multi_test_suite_batch_api(self):
        """Tests that a multi-test suite array (list of test dictionaries with formulas) is evaluated end-to-end."""
        multi_payload = [
            {
                "test_id": "test_suite_1",
                "description": "Rose Jasmine floral blend",
                "substrate": "skin",
                "formula": [
                    {"name": "Benzyl Acetate", "smiles": "CC(=O)OCC1=CC=CC=C1", "quantity_pct": 50},
                    {"name": "2-Phenylethanol", "smiles": "OCCc1ccccc1", "quantity_pct": 50}
                ]
            },
            {
                "test_id": "test_suite_2",
                "description": "Citrus splash",
                "substrate": "blotter",
                "formula": [
                    {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "quantity_pct": 70},
                    {"name": "Citral", "smiles": "CC(=CCCC(=CC=O)C)C", "quantity_pct": 30}
                ]
            }
        ]
        resp = await self.client.request("POST", "/api/evaluate", json=multi_payload)
        self.assertEqual(resp.status, 200)
        data = await resp.json()

        self.assertEqual(data["status"], "success")
        self.assertEqual(data["eval_type"], "multi_test_suite")
        self.assertEqual(data["total_tests"], 2)
        self.assertEqual(len(data["tests"]), 2)
        self.assertEqual(len(data["suite_summary"]), 2)

        test1 = data["tests"][0]
        self.assertEqual(test1["test_id"], "test_suite_1")
        self.assertEqual(test1["substrate"], "skin")
        self.assertIn("observer_matrix_summary", test1)
        print("✅ Multi-Test Suite Batch Evaluation Verified: Both test cases processed with complete matrices.")

    @unittest_run_loop
    async def test_trajectory_temp_interpolation_api(self):
        """Tests /api/trajectory with 10 min -> 2 h, 30C -> 40C temperature ramp."""
        formula = [
            {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "ratio": 0.50},
            {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.35},
            {"name": "Coumarin", "smiles": "O=C1OC2=CC=CC=C2C=C1", "ratio": 0.15},
        ]
        time_pts = [0.0, 0.1667, 1.0833, 2.0, 4.0]
        payload_ramp = {
            "formula": formula,
            "time_points": time_pts,
            "substrate": "blotter",
            "observer_id": "western_perfumer",
            "temp_profile": {
                "mode": "ramp",
                "t_start_hours": 10.0 / 60.0,
                "t_end_hours": 2.0,
                "temp_start_c": 30.0,
                "temp_end_c": 40.0,
            },
        }
        resp = await self.client.request("POST", "/api/trajectory", json=payload_ramp)
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("temp_profile", data)
        self.assertFalse(data["temp_profile"]["is_constant"])

        traj = data["trajectory"]
        self.assertAlmostEqual(traj["0.0"]["temp_celsius"], 30.0, places=2)
        self.assertAlmostEqual(traj["0.1667"]["temp_celsius"], 30.0, places=2)
        self.assertAlmostEqual(traj["1.0833"]["temp_celsius"], 35.0, delta=0.15)
        self.assertAlmostEqual(traj["2.0"]["temp_celsius"], 40.0, places=2)
        self.assertAlmostEqual(traj["4.0"]["temp_celsius"], 40.0, places=2)

        # Compare remaining mass at 2.0 h against default 25C
        payload_default = {
            "formula": formula,
            "time_points": time_pts,
            "substrate": "blotter",
            "observer_id": "western_perfumer",
        }
        resp_def = await self.client.request("POST", "/api/trajectory", json=payload_default)
        self.assertEqual(resp_def.status, 200)
        data_def = await resp_def.json()
        self.assertLess(
            traj["2.0"]["total_surface_mass_mg"],
            data_def["trajectory"]["2.0"]["total_surface_mass_mg"],
        )

    @unittest_run_loop
    async def test_trajectory_invalid_temp_profile_returns_400(self):
        """Tests /api/trajectory rejects invalid temp_profile with HTTP 400."""
        base_formula = [
            {"name": "Limonene", "smiles": "CC1=CCC(CC1)C(=C)C", "ratio": 0.60},
            {"name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C", "ratio": 0.40},
        ]
        bad_time = {
            "formula": base_formula,
            "time_points": [0.0, 1.0, 2.0],
            "substrate": "blotter",
            "observer_id": "western_perfumer",
            "temp_profile": {
                "mode": "ramp",
                "t_start_hours": 3.0,
                "t_end_hours": 1.0,
                "temp_start_c": 30.0,
                "temp_end_c": 40.0,
            },
        }
        resp1 = await self.client.request("POST", "/api/trajectory", json=bad_time)
        self.assertEqual(resp1.status, 400)
        d1 = await resp1.json()
        self.assertEqual(d1["status"], "error")

        bad_range = {
            "formula": base_formula,
            "time_points": [0.0, 1.0, 2.0],
            "substrate": "blotter",
            "observer_id": "western_perfumer",
            "temp_profile": {
                "mode": "ramp",
                "t_start_hours": 0.0,
                "t_end_hours": 2.0,
                "temp_start_c": 30.0,
                "temp_end_c": 120.0,
            },
        }
        resp2 = await self.client.request("POST", "/api/trajectory", json=bad_range)
        self.assertEqual(resp2.status, 400)
        d2 = await resp2.json()
        self.assertEqual(d2["status"], "error")

    @unittest_run_loop
    async def test_evaluate_with_temp_profile(self):
        """Tests /api/evaluate supports temp_profile and returns biophysics.temp_celsius."""
        payload = {
            "formula": [
                {"smiles": "CC1=CCC(CC1)C(=C)C", "quantity_pct": 50, "name": "Limonene"},
                {"smiles": "CC(=CCCC(C)(C=C)O)C", "quantity_pct": 35, "name": "Linalool"},
                {"smiles": "O=C1OC2=CC=CC=C2C=C1", "quantity_pct": 15, "name": "Coumarin"},
            ],
            "substrate": "blotter",
            "time_points": [0.0, 1.0, 2.0],
            "observers": ["western_perfumer"],
            "temp_profile": {
                "mode": "ramp",
                "t_start_hours": 10.0 / 60.0,
                "t_end_hours": 2.0,
                "temp_start_c": 30.0,
                "temp_end_c": 40.0,
            },
        }
        resp = await self.client.request("POST", "/api/evaluate", json=payload)
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("temp_profile", data)
        self.assertEqual(data["results_by_timestamp"]["2.00"]["biophysics"]["temp_celsius"], 40.0)


if __name__ == "__main__":
    import unittest
    unittest.main()
