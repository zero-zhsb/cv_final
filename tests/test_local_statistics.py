"""Geometry and fitting isolation checks for local normal statistics."""
import unittest
import numpy as np
from src.part3.local_statistics import pca_basis, residual_energy, compose_score, fit_local_statistics


class LocalStatisticsTests(unittest.TestCase):
    def test_residual_measures_distance_outside_normal_plane(self):
        rng = np.random.default_rng(4)
        normal = np.column_stack([rng.normal(size=(200,2)), np.zeros(200)])
        mean, basis = pca_basis(normal)
        np.testing.assert_allclose(residual_energy(np.array([[0,0,0],[0,0,3]], dtype='float32'), mean, basis),
                                   [0,9], atol=1e-6)

    def test_query_does_not_change_fitted_statistics(self):
        rng = np.random.default_rng(2)
        bank = rng.normal(size=(200,8)).astype('float32')
        before = bank.copy()
        stats = fit_local_statistics(bank, seed=3)
        mean, basis = stats['bases'][0]
        snapshot = (mean.copy(), basis.copy())
        residual_energy(bank*100, mean, basis)
        np.testing.assert_array_equal(bank, before)
        np.testing.assert_array_equal(mean, snapshot[0])
        np.testing.assert_array_equal(basis, snapshot[1])

    def test_combination_and_ablations_obey_known_geometry(self):
        near = np.array([0.,.25,1.], dtype='float32')
        residual = np.array([.4,.5,2.], dtype='float32')
        radius = np.array([1.,.5,2.])
        np.testing.assert_allclose(compose_score(near,residual,radius,'joint_density'), [0,np.sqrt(.125),np.sqrt(.5)])
        np.testing.assert_allclose(compose_score(near,residual,np.ones(3),'joint_density'),
                                   compose_score(near,residual,np.ones(3),'nn_subspace'))
        np.testing.assert_allclose(compose_score(near,residual,radius,'density'), [0,.5,.5])

    def test_invalid_components_fail(self):
        for radius in [0.,-1.,float('nan')]:
            with self.assertRaises(ValueError):
                compose_score(np.array([1.]),np.array([1.]),np.array([radius]),'joint_density')


if __name__ == '__main__':
    unittest.main()
