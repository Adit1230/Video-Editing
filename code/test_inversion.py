"""Analytical tests for fixed-point inversion, runnable without GPU or PyTorch."""
import unittest
import numpy as np
from inversion import fixed_point_solve


class FixedPointTests(unittest.TestCase):
    def test_solves_inverse_of_deterministic_ddim(self):
        # DDIM forward reverse-step algebra: x_t = A*x_prev + B*eps(x_t).
        alpha_previous, alpha_next = .8, .5
        a = np.sqrt(alpha_next / alpha_previous)
        b = np.sqrt(1-alpha_next) - a*np.sqrt(1-alpha_previous)
        previous = np.array([.7, -.2])
        slope, bias = .2, .1
        expected = (a*previous + b*bias) / (1-b*slope)
        def predict(x, final): return slope*x + bias
        def update(noise, anchor): return a*anchor + b*noise
        one = fixed_point_solve(previous, predict, update, 1)
        refined = fixed_point_solve(previous, predict, update, 12)
        np.testing.assert_allclose(refined, expected, rtol=1e-11, atol=1e-11)
        # Reconstruct the cleaner latent using the noise at the solved x_t.
        eps = predict(refined, True)
        x0 = (refined-np.sqrt(1-alpha_next)*eps) / np.sqrt(alpha_next)
        recovered = np.sqrt(alpha_previous)*x0 + np.sqrt(1-alpha_previous)*eps
        np.testing.assert_allclose(recovered, previous, atol=1e-11)
        self.assertLess(np.max(abs(refined-expected)), np.max(abs(one-expected)))
        np.testing.assert_array_equal(previous, [.7, -.2])

    def test_only_final_evaluation_is_marked_for_cache(self):
        calls, recorded = [], []
        def predict(x, final):
            calls.append(final)
            if final: recorded.append(x.copy())
            return .25*x
        result = fixed_point_solve(np.array([1.]), predict,
                                   lambda noise, anchor: anchor+noise, 4)
        self.assertEqual(calls, [False, False, False, True])
        self.assertEqual(len(recorded), 1)
        np.testing.assert_allclose(recorded[0], [1.328125])
        np.testing.assert_allclose(result, [1.33203125])

    def test_relaxation_and_validation(self):
        result = fixed_point_solve(np.array([1.]), lambda x, final: x,
                                   lambda noise, anchor: 2*anchor, 2, .5)
        np.testing.assert_allclose(result, [1.75])
        for iterations in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                fixed_point_solve(1., lambda x, final: x, lambda n, a: a, iterations)
        for relaxation in [0, -1, 1.1, float('nan'), float('inf'), True]:
            with self.assertRaises(ValueError):
                fixed_point_solve(1., lambda x, final: x, lambda n, a: a, 2, relaxation)


class AndersonTests(unittest.TestCase):
    def setUp(self):
        try:import torch
        except ImportError:self.skipTest('PyTorch not installed')

    def test_zero_memory_is_the_plain_iteration_and_rejects_bad_values(self):
        import torch
        g=lambda x,final:.3*x+1.;step=lambda noise,anchor:anchor+noise
        a=fixed_point_solve(torch.tensor([1.,2.]),g,step,5);b=fixed_point_solve(torch.tensor([1.,2.]),g,step,5,anderson=0)
        torch.testing.assert_close(a,b)
        with self.assertRaises(ValueError):fixed_point_solve(torch.tensor([1.]),g,step,2,anderson=-1)

    def test_acceleration_converges_where_the_plain_iteration_oscillates(self):
        import torch
        # map x -> 2 - x has derivative -1: plain iteration cycles between two values forever; the fixed point is 1.
        predict=lambda x,final:2.-x;step=lambda noise,anchor:noise   # proposal = 2 - x
        start=torch.tensor([3.,-1.,.5])
        plain=fixed_point_solve(start,predict,step,40)
        self.assertGreater(float((plain-1).abs().max()),1.)
        fast=fixed_point_solve(start,predict,step,6,anderson=3)
        torch.testing.assert_close(fast,torch.ones(3),atol=1e-5,rtol=0)

    def test_acceleration_reaches_a_tighter_fixed_point_than_damped_iteration_in_equal_calls(self):
        import torch
        torch.manual_seed(0);m=torch.randn(8,8)*.12;q=torch.randn(8)       # affine map with a non-trivial Jacobian and spectral radius < 1
        predict=lambda x,final:m@x+q;step=lambda noise,anchor:noise            # proposal = m x + q
        exact=torch.linalg.solve(torch.eye(8)-m,q);start=torch.zeros(8)
        damped=fixed_point_solve(start,predict,step,10,relaxation=.5);fast=fixed_point_solve(start,predict,step,10,relaxation=.5,anderson=4)
        self.assertLess(float((fast-exact).norm()),float((damped-exact).norm())*1e-3)


if __name__ == '__main__':
    unittest.main()
