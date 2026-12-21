"""Fast tests for the numerical conventions and the complete paper replay."""
import os
import tempfile
from pathlib import Path
import unittest

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from ctns import core, fidelity, finite, gaussian, run, tables, verify
from simulation.stage import stage

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"


class Paper(unittest.TestCase):
    def test_archive(self):
        self.assertGreater(verify.integrity(ROOT), 60)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path/"data").write_bytes(b"changed input")
            (path/"SHA256SUMS").write_text("0"*64 + "  data\n")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                verify.integrity(path)

    def test_leave_one_out(self):
        x = np.array([1., 3., 6., 8.])
        jack = core.jack(x)
        np.testing.assert_array_equal(jack, [18,17,15,12,10])
        self.assertAlmostEqual(core.se(jack), np.linalg.norm(core.influence(jack)))
        means = jack / np.r_[len(x), np.full(len(x), len(x)-1)]
        self.assertAlmostEqual(core.se(means), x.std(ddof=1)/np.sqrt(len(x)))

    def test_masses(self):
        r = np.array([2., 2.5, 3., 3.5, 4.])
        y = .21 + .14/r**2
        sigma = np.linspace(.01, .02, len(r))
        beta, cov, weights, chi2 = core.linear_fit(r, y, sigma)
        np.testing.assert_allclose(beta, [.21, .14])
        np.testing.assert_allclose(cov, (weights*sigma**2) @ weights.T)
        self.assertLess(chi2, 1e-20)

    def test_uv_limit(self):
        k = np.array([100., 200.])
        self.assertTrue(np.all(gaussian.variance(k, True) >= 1.))
        self.assertTrue(np.all(gaussian.variance(k, False) < 1.))
        matched = gaussian.energy(k, gaussian.MATCHED)
        half = gaussian.energy(k, gaussian.MATCHED/2)
        self.assertAlmostEqual(matched[1]/matched[0], 1/16, delta=.001)
        self.assertAlmostEqual(half[1]/half[0], 1., delta=.005)

    def test_interval_and_shift(self):
        np.testing.assert_array_equal(fidelity.upper(np.ones(10)), [1.,0.,1.])
        for geo, tag, duration in [("sphere","s300",1.36), ("torus","t200",.8)]:
            f = fidelity.estimate(DATA/geo, tag)
            b = f["joint"]
            x = np.geomspace(b["gamma"],1e5,20000)
            self.assertTrue(np.all(b["a"] + b["b"]*np.exp(-duration*x) >= x**-2))
            self.assertAlmostEqual(b["F"], 1-(b["low"]+b["high"]+b["pole"])**2)
            self.assertLess(f["margin200"]["F"], b["F"])

    def test_shared_mass_errors(self):
        fit, effect, shared = finite.calibration(DATA/"auxiliary")
        self.assertEqual(len(effect[shared]), 128)
        self.assertAlmostEqual(fit["mass_se"], np.linalg.norm(effect))

    def test_native_staging(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ("mass", "r4", "torus", "sphere", "two", "auxiliary"):
                path = Path(work)/name
                stage(name,path)
                self.assertTrue((path/"campaign.sh").is_file())
                with self.assertRaises(SystemExit):
                    stage(name,path)
            self.assertTrue((Path(work)/"mass/mf/aux/work/cert/out/base300_1.npz").is_file())
            self.assertTrue((Path(work)/"auxiliary/gaussian/g58_300.json").is_file())

    def test_all_tables(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            result = run.compute(DATA,out,quick=True)
            rows = tables.write(out,result)
            verify.unrounded(out, ROOT/"expected")
            report = verify.printed(out,result,rows,ROOT/"expected")
            self.assertEqual(sum(report["table_rows"].values()),99)
            rows["I"][0] += "1"
            with self.assertRaisesRegex(ValueError,"Table I row 1"):
                verify.printed(out,result,rows,ROOT/"expected")


if __name__ == "__main__":
    unittest.main()
