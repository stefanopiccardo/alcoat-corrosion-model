"""Coverage of the posterior intervals over many synthetic datasets.

A 94 % interval should contain the true value in about 94 % of datasets;
a single dataset can miss by chance. This script repeats the recovery
check for 20 noise seeds and prints, per parameter, how often the truth
falls inside the interval and the mean z-score (mean - true) / sd.

    python examples/interval_coverage.py         # ~15 min
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polfit.synthetic import recovery_run  # noqa: E402

SEEDS = range(2026, 2046)

if __name__ == "__main__":
    rows = []
    for s in SEEDS:
        t, info = recovery_run(noise_seed=s)
        t["seed"], t["max_r_hat"] = s, info["max_r_hat"]
        t["divergences"] = info["divergences"]
        rows.append(t)
        print(f"seed {s}: {int(t['inside'].sum())}/{len(t)} inside, "
              f"divergences {info['divergences']}", flush=True)
    a = pd.concat(rows)
    a["z"] = (a["mean"] - a["true"]) / a["sd"]
    print(a.groupby("parameter", sort=False)
           .agg(coverage=("inside", "mean"), mean_z=("z", "mean"),
                sd_z=("z", "std")).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"all parameters inside: {int(a.groupby('seed')['inside'].all().sum())}"
          f"/{len(SEEDS)} datasets; overall coverage {a['inside'].mean():.3f}")
