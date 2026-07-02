"""Sanity checks for SW3D + variance hinge.

Stdlib unittest only (no pytest in the overlay). Run from the project root:

    singularity exec --overlay /scratch/ap7151/envs/pytorch.ext3:ro \
        /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
        /bin/bash -c "source /ext3/env.sh && \
            cd /scratch/ap7151/neurips-week/05_thiago-e2e && \
            python3 -m unittest tests.test_losses -v"
"""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from losses import sliced_wasserstein_3d, sw3d_temporal, variance_hinge
from losses.variance_hinge import trace_cov


class TestSlicedWasserstein3D(unittest.TestCase):
    def test_self_distance_is_near_zero(self):
        torch.manual_seed(0)
        cloud = torch.randn(512, 3)
        val = sliced_wasserstein_3d(cloud, cloud, n_slices=256, p=2)
        self.assertLess(float(val), 1e-5)

    def test_increases_with_shift_magnitude(self):
        torch.manual_seed(0)
        cloud = torch.randn(512, 3)
        shifts = [0.0, 0.5, 1.0, 2.0, 4.0]
        vals = []
        for s in shifts:
            torch.manual_seed(1)
            v = sliced_wasserstein_3d(cloud, cloud + s, n_slices=128, p=2)
            vals.append(float(v))
        for a, b in zip(vals, vals[1:]):
            self.assertGreaterEqual(b, a, msg=f"non-monotonic: {vals}")
        self.assertGreater(vals[-1], vals[0] + 1.0)

    def test_permutation_invariant(self):
        torch.manual_seed(0)
        a = torch.randn(256, 3)
        b = torch.randn(256, 3)
        perm_a = torch.randperm(256)
        perm_b = torch.randperm(256)
        torch.manual_seed(7)
        v1 = sliced_wasserstein_3d(a, b, n_slices=128, p=2)
        torch.manual_seed(7)
        v2 = sliced_wasserstein_3d(a[perm_a], b[perm_b], n_slices=128, p=2)
        self.assertTrue(torch.allclose(v1, v2, atol=1e-6))

    def test_grad_flows(self):
        torch.manual_seed(0)
        a = torch.randn(128, 3, requires_grad=True)
        b = torch.randn(128, 3)
        v = sliced_wasserstein_3d(a, b, n_slices=64, p=2)
        v.backward()
        self.assertIsNotNone(a.grad)
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue((a.grad != 0).any())


class TestSW3DTemporal(unittest.TestCase):
    def test_same_distribution_low_loss(self):
        torch.manual_seed(0)
        n = 4096
        pred = torch.randn(n, 3)
        times = torch.linspace(0.0, 100.0, n)
        val, _ = sw3d_temporal(pred, times, n_bins=20, n_slices=128, p=2,
                               mode="adjacent", min_spikes_per_bin=16)
        self.assertLess(float(val), 0.2)

    def test_drift_increases_loss(self):
        torch.manual_seed(0)
        n = 4096
        base = torch.randn(n, 3)
        times = torch.linspace(0.0, 100.0, n)
        drift = torch.zeros(n, 3)
        drift[:, 1] = (times - 50.0) * 0.5  # ±25 µm peak shift
        pred_drift = base + drift
        torch.manual_seed(1)
        v_baseline, _ = sw3d_temporal(base, times, n_bins=20, n_slices=128, p=2)
        torch.manual_seed(1)
        v_drift, _    = sw3d_temporal(pred_drift, times, n_bins=20, n_slices=128, p=2)
        self.assertGreater(float(v_drift), float(v_baseline) + 0.5)

    def test_grad_flows(self):
        torch.manual_seed(0)
        n = 2048
        pred = torch.randn(n, 3, requires_grad=True)
        times = torch.linspace(0.0, 50.0, n)
        val, _ = sw3d_temporal(pred, times, n_bins=15, n_slices=64, p=2)
        val.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad != 0).any())

    def test_drops_sparse_bins(self):
        torch.manual_seed(0)
        pred = torch.randn(80, 3)
        times = torch.zeros(80)
        times[:60] = 0.0
        times[60:70] = 50.0
        times[70:80] = 99.0
        val, dropped = sw3d_temporal(pred, times, n_bins=10, n_slices=32,
                                     p=2, min_spikes_per_bin=16)
        self.assertEqual(float(val), 0.0)
        self.assertGreaterEqual(dropped, 9)


class TestVarianceHinge(unittest.TestCase):
    def test_zero_when_above_tau(self):
        torch.manual_seed(0)
        cloud = torch.randn(512, 3) * 10.0
        val = variance_hinge(cloud, tau=10.0)
        self.assertEqual(float(val), 0.0)

    def test_positive_below_tau_and_decreases_with_spread(self):
        torch.manual_seed(0)
        base = torch.randn(512, 3)
        tight = base * 0.1
        medium = base * 0.5
        tau = float(trace_cov(base).item())
        v_tight = float(variance_hinge(tight, tau))
        v_medium = float(variance_hinge(medium, tau))
        self.assertGreater(v_tight, 0.0)
        self.assertGreater(v_medium, 0.0)
        self.assertGreater(v_tight, v_medium)

    def test_grad_pushes_outward(self):
        torch.manual_seed(0)
        base = torch.randn(512, 3)
        tau = 10.0
        cloud = (base * 0.1).clone().requires_grad_(True)
        v = variance_hinge(cloud, tau=tau)
        self.assertGreater(float(v), 0.0)
        v.backward()
        self.assertTrue(torch.isfinite(cloud.grad).all())
        self.assertTrue((cloud.grad != 0).any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
