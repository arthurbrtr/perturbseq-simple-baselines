from pathlib import Path

import numpy as np
import pandas as pd
from norman_data import PATH, RESULTS

from perturbation_eval.pipeline import parse_targets

DIRECTORY = Path(PATH).parent
SEED = 0
N_DRAWS = 20


def group_stats(counts, sums, sumsq):
    n = counts[:, None]
    mean = sums / n
    var = (sumsq - n * mean ** 2) / np.maximum(n - 1, 1)
    return mean, np.maximum(var, 0)


def noise_ratio(gap, variance):
    return float(np.mean(gap ** 2) / np.mean(variance))


def benjamini_hochberg(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(ranked, 1)
    return q


def main():
    cache = np.load(DIRECTORY / "noise_cache.npz", allow_pickle=False)
    groups = cache["groups"].tolist()
    counts = cache["counts"]
    mean, var = group_stats(counts, cache["sums"], cache["sumsq"])
    controls = cache["controls"].astype(np.float64)
    index = {g: i for i, g in enumerate(groups)}
    rng = np.random.default_rng(SEED)
    rows, null_rows = [], []
    for name in groups:
        genes = parse_targets(name, "_")
        if len(genes) != 2 or not all(g in index for g in genes):
            continue
        d, a, b, c = index[name], index[genes[0]], index[genes[1]], 0
        gap = mean[d] - mean[a] - mean[b] + mean[c]
        variance = (var[d] / counts[d] + var[a] / counts[a]
                    + var[b] / counts[b] + var[c] / counts[c])
        rows.append({
            "pair": name, "n_cells_double": int(counts[d]),
            "n_cells_first": int(counts[a]), "n_cells_second": int(counts[b]),
            "gap_rms": float(np.sqrt(np.mean(gap ** 2))),
            "noise_rms": float(np.sqrt(np.mean(variance))),
            "noise_ratio": noise_ratio(gap, variance),
            "observed_rms": float(np.sqrt(np.mean((mean[d] - mean[c]) ** 2))),
            "gap_beyond_noise_rms": float(np.sqrt(max(
                np.mean(gap ** 2) - np.mean(variance), 0)))})
        n_d, n_a, n_b = int(counts[d]), int(counts[a]), int(counts[b])
        for _ in range(N_DRAWS):
            order = rng.permutation(len(controls))
            parts = np.split(order, np.cumsum([n_d, n_a, n_b]))
            stats = [(controls[p].mean(axis=0), controls[p].var(axis=0, ddof=1),
                      len(p)) for p in parts]
            (m_d, v_d, k_d), (m_a, v_a, k_a), (m_b, v_b, k_b), (m_c, v_c, k_c) = stats
            null_gap = m_d - m_a - m_b + m_c
            null_var = v_d / k_d + v_a / k_a + v_b / k_b + v_c / k_c
            null_rows.append({"pair": name,
                              "noise_ratio": noise_ratio(null_gap, null_var)})
    pairs = pd.DataFrame(rows)
    pairs["gap_share_of_effect"] = (pairs["gap_beyond_noise_rms"]
                                    / pairs["observed_rms"])
    null = pd.DataFrame(null_rows)
    sorted_null = np.sort(null["noise_ratio"].to_numpy())
    exceed = len(sorted_null) - np.searchsorted(
        sorted_null, pairs["noise_ratio"].to_numpy(), side="left")
    pairs["p_value"] = (1 + exceed) / (1 + len(sorted_null))
    pairs["q_value"] = benjamini_hochberg(pairs["p_value"].to_numpy())
    pairs.sort_values("noise_ratio", ascending=False).to_csv(
        RESULTS / "pairs_noise.csv", index=False)
    null.to_csv(RESULTS / "pairs_noise_null.csv", index=False)
    print(len(pairs), "pairs;", (pairs["q_value"] < 0.05).sum(),
          "with q < 0.05")
    print("noise ratio under control cells only: median",
          round(float(null["noise_ratio"].median()), 2), "95th percentile",
          round(float(null["noise_ratio"].quantile(0.95)), 2))
    print("noise ratio of the real pairs: median",
          round(float(pairs["noise_ratio"].median()), 1), "min",
          round(float(pairs["noise_ratio"].min()), 1))


if __name__ == "__main__":
    main()
