"""Check the noisy sweep catalog and the matrices returned by guard cases."""

import unittest

import fatqat as fq
import fatqat.operations as ops
import numpy as np

import runner
from benchmarks._harness import _selected_cases
from benchmarks.bench_dm_sweep import _program


def selected(profile):
    return {
        case.name: case
        for case in _selected_cases(
            runner.CASES, profile, False, ["simulator.sweep.dm_numba_*"]
        )
    }


class DensitySweepTests(unittest.TestCase):
    def test_profiles_cover_dense_and_diagonal_sweeps(self):
        guard = selected("guard")
        full = selected("full")
        self.assertEqual(len(full), 21)
        self.assertEqual(
            set(guard),
            {
                "dm_numba_cphase_4x2_64rows",
                "dm_numba_subspacery_3x3_16rows",
                "dm_numba_subspacery_4x3_16rows",
                "dm_numba_subspacerz_4x3_16rows",
                "dm_numba_subspacerz_2x4_16rows",
                "dm_numba_subspacerx_2x3_3x2_16rows",
            },
        )
        for name, case in guard.items():
            self.assertIs(case.setup, full[name].setup)
        for case in full.values():
            self.assertTrue(case.parameters["fusion"])
            self.assertEqual(case.parameters["method"], "density_matrix")
        for axis in ("rx", "ry", "rz"):
            self.assertEqual(
                {
                    c.parameters["system_size"]
                    for name, c in full.items()
                    if f"subspace{axis}" in name and name.endswith("x2_16rows")
                },
                {54, 72},
            )

    def test_guard_rows_match_individually_bound_numpy(self):
        for name, case in selected("guard").items():
            with self.subTest(case=name):
                info = case.parameters
                gate = getattr(ops, info["gate"])
                dims = info["dimensions"]
                width = dims.count(dims[0])
                noise = fq.NoiseModel()
                noise.add(fq.noise.Depolarizing(p=0.015), operation=gate)
                reference = fq.simulator.Simulator("DM", runtime="numpy", noise=noise)
                prepared = case.setup()
                results = prepared.run()
                self.assertEqual(prepared.diagnostics(results)["rows"], info["rows"])
                for i, angle in ((0, 0.17), (-1, 2.67)):
                    program = _program(dims[0], width, len(dims) - width, gate, angle)
                    expected = (
                        reference.run(
                            program,
                            shots=0,
                            result_config={"counts": False, "final_state": True},
                        )
                        .result()
                        .get_density_matrix()
                    )
                    np.testing.assert_allclose(
                        results[i].get_density_matrix(),
                        expected,
                        rtol=1e-11,
                        atol=1e-11,
                    )
                self.assertFalse(
                    np.allclose(
                        results[0].get_density_matrix(),
                        results[-1].get_density_matrix(),
                    )
                )
