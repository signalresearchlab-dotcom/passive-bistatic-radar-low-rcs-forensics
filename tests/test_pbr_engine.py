import unittest
from scripts.pbr_low_rcs_engine import run_pbr_simulation_and_eca

class TestPassiveBistaticRadar(unittest.TestCase):
    def test_eca_clutter_cancellation_and_zero_error_target_lock(self):
        rep = run_pbr_simulation_and_eca()
        self.assertGreaterEqual(rep["eca_clutter_suppression_db"], 35.0)
        self.assertEqual(rep["range_error_m"], 0.0)
        self.assertEqual(rep["doppler_error_hz"], 0.0)
        self.assertGreaterEqual(rep["post_eca_caf_snr_db"], 45.0)

if __name__ == "__main__":
    unittest.main()
