"""Parameter-recovery test: synthetic zinc curves generated from known
kinetics are fitted; every true parameter must lie within 3.5 posterior
standard deviations of its posterior mean, with R-hat < 1.01 and no
divergences.

    python tests/test_recovery.py      (or: pytest tests)     ~1 min

Fixed seeds: noise 2026, sampler 42, so the result is deterministic.
Why 3.5 sd and not "inside the 94 % interval": with eight parameters a
correct fit puts at least one of them outside its 94 % interval in about
40 % of datasets (1 - 0.94**8), so that rule fails by chance. At 3.5 sd a
correct fit fails in about 0.4 % of datasets. The rule was set from this
count, before choosing the seed. The interval coverage itself is checked
over 20 datasets by examples/interval_coverage.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polfit.synthetic import recovery_run  # noqa: E402

NOISE_SEED, SAMPLER_SEED = 2026, 42
Z_MAX = 3.5


def test_recovery():
    table, info = recovery_run(noise_seed=NOISE_SEED, seed=SAMPLER_SEED)
    table["z"] = (table["mean"] - table["true"]) / table["sd"]
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"max R-hat {info['max_r_hat']:.4f}, divergences {info['divergences']}")
    assert info["sweep_errors"] == 0
    # fitting one branch to the net current biases log10|j| by < 0.005 dec
    assert info["branch_bias"] < 0.005
    # the replicate estimate recovers the injected noise (0.03 dec) within 15 %
    s = info["sigma"]["sigma_log10j"]
    assert ((s / info["noise_sd"] - 1).abs() < 0.15).all(), s
    assert info["max_r_hat"] < 1.01
    assert info["divergences"] == 0
    far = table[table["z"].abs() >= Z_MAX]
    assert far.empty, f"truth {Z_MAX} sd or more from the posterior mean:\n{far}"


if __name__ == "__main__":
    test_recovery()
    print("test_recovery: ok")
