"""Collect only the K=13 measurements, retaining the pinned scalar basis."""
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    parts = []
    for i in (0, 160):
        with np.load(Path("compare/data") / f"extended_{i}.npz") as a:
            parts.append(dict(mat=a["mat"][:, 3], ins=a["ins"][:, 3], stats=a["stats"]))
    np.savez_compressed("compare/data/blocks.npz",
                        **{k:np.concatenate([d[k] for d in parts]) for k in parts[0]})
