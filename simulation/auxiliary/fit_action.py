"""Repeat the eight-direction auxiliary fit with the archived pilot mass.

The model supplies the proposal, the starting vector and the mass shift.
The final coefficients are only used for the diagnostic at the end.
"""
import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "gaussian"))
from polycheck import Polys, fit, f

q = json.loads(Path("gaussian/g58_300.json").read_text())
r = q["refit"]
z = np.load("draws/z300_30.compact.npy").reshape(-1, 2, 2, 37**2)
assert len(z) == r["ntrain"] == 6144
c = Polys(3., 36, z.astype(float), st=q["st"], batch=16, expanded=False)
t = np.array(r["diag"]["initial"])
c.cos_controls = False
c.learn(t)
dm = r["dm"]
c.arr["etc"][:, 0] += (r["g"] - 68)*c.arr["etc"][:, 2]/24
c.g = r["g"]
B = f.rat.train(c, t, ridge=.004)
reg = np.r_[f.rat.regular(c), np.full(3, .004*(c.R/2.)**2)]
x, diag = fit(c, B, t, dm, 8, reg)
theta = c.params(x)[1]
np.savez("refit.npz", t=x, theta=theta, beta=c.beta, mass=r["target"])
print("Fitted coordinates", x[:8])
print("Largest absolute change from the archived fit", np.max(np.abs(x-q["base"]["t"])))
