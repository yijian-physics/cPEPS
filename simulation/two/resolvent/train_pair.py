"""Fit the S5 coefficients on 64 independent training batches."""
from pathlib import Path
import sys
import csv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "simple"))
import learn

train = learn.data(range(64), True)
idx = [3, 6]
coef = learn.solve(train, idx)[idx]
np.savez_compressed("simple/fit.npz", ll=train.ll, V=train.V, F=train.F[:, idx],
                    D=train.D[:, idx], H=train.H[:, idx][:, :, idx])
with open("compare/coefficients.csv", "w", newline="") as stream:
    w = csv.writer(stream)
    w.writerow(["model", "fit", "Q3", "leg"])
    w.writerow(["Q3+leg", "VMC", *coef])
print("Fitted S5 vacuum", coef)
