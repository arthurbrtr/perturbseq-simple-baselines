import shutil
from pathlib import Path

import pandas as pd
from norman_data import RESULTS
from run_norman_models import prepare

from perturbation_eval.modelrun import learning_curve


def main(results_dir=RESULTS):
    results_dir = Path(results_dir)
    parts = sorted((results_dir / "parts").glob("models_singles_*.csv"))
    table = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    table.to_csv(results_dir / "models_singles.csv", index=False)
    summary = (table.groupby(["representation", "model"])
               [["l2", "top_l2", "residual_pearson"]].median().round(4))
    summary.to_csv(results_dir / "models_summary.csv")
    print(summary.to_string())

    real = summary[~summary.index.get_level_values(1).str.contains(
        "shuffled|mean|oracle")]
    best = real["residual_pearson"].idxmax()
    print("best by residual correlation:", best)
    _names, targets, features = prepare()
    curve = learning_curve(features, targets, *best, [0.3, 0.5, 0.75, 1.0])
    curve.to_csv(results_dir / "models_learning_curve.csv", index=False)
    print(curve.groupby("n_train")[["l2", "mean_l2", "residual_pearson"]]
          .median().round(4))
    shutil.rmtree(results_dir / "parts")


if __name__ == "__main__":
    main()
