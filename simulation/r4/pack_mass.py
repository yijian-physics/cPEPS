"""Select only the first (K=17) subspace of the joint K=17,19,21 measurements."""
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    keys = {"00": 3, "01": 2, "11": 2, "20": 2}
    out = {k:np.empty((2, 512, 3, n, n)) for k, n in keys.items()}
    for r in range(2):
        for i in range(512):
            with np.load(Path("samples") / f"meas{r}_{i:05}.npz") as batch:
                for k, n in keys.items():
                    out[k][r, i] = batch[k][:, :n, :n]
    np.savez_compressed("samples/s400.npz", **out)
