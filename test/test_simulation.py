import unittest

import numpy as np

from mecanum_ftc.simulation import identify_healthy_dmd, mecanum_matrix


class SimulationModelTest(unittest.TestCase):
    def test_inverse_kinematics_reconstructs_body_twist(self):
        body_matrix = mecanum_matrix(0.04, 0.09, 0.09)
        desired = np.array([0.12, -0.07, 0.2])
        wheel_rates = np.linalg.pinv(body_matrix) @ desired
        np.testing.assert_allclose(body_matrix @ wheel_rates, desired, atol=1e-12)

    def test_healthy_dmd_fit_is_stable_and_accurate(self):
        a, b, rmse = identify_healthy_dmd(0.01, 0.08)
        self.assertGreater(a, 0.0)
        self.assertLess(a, 1.0)
        self.assertGreater(b, 0.0)
        self.assertLess(rmse, 1e-10)


if __name__ == "__main__":
    unittest.main()
