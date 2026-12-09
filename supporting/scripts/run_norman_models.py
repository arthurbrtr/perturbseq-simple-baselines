import sys
from pathlib import Path

from norman_data import PATH, RESULTS, cached_effects, split_by_order

from perturbation_eval.modelrun import prepare_arrays
from perturbation_eval.singlemodels import evaluate_single_models

N_JOBS = 4


def prepare(path=PATH):
    names, effects, gene_names = cached_effects(path)
    singles, _ = split_by_order(names)
    names = [names[i] for i in singles]
    return prepare_arrays(names, effects[singles], gene_names,
                          Path(path).parent / "controls_cache.npz")


def main(n_repeats=4, first_repeat=0, path=PATH, results_dir=RESULTS):
    names, targets, features = prepare(path)
    print(f"{len(names)} single perturbations with all representations")
    table = evaluate_single_models(
        features, targets, names, n_repeats=n_repeats, n_jobs=N_JOBS,
        first_repeat=first_repeat)
    parts = Path(results_dir) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    table.to_csv(parts / f"models_singles_{first_repeat}.csv", index=False)
    print("repeats", first_repeat, "to", first_repeat + n_repeats - 1,
          "done")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4,
         int(sys.argv[2]) if len(sys.argv) > 2 else 0)
