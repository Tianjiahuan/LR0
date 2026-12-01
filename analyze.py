import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import optuna
import yaml

from search import DATABASE, STUDY
from train import accuracy, read_csv, setup_tracking, write_json

OUT = Path("output")


def records(folder, split):
    return {int(row["index"]): (row["y_true"], row["y_pred"])
            for row in read_csv(folder / "predictions.csv") if row["split"] == split}


def compare(base, best, split):
    a, b = records(base, split), records(best, split)
    assert a.keys() == b.keys()
    fixed = spoiled = 0
    examples = []
    for index, (true, predicted) in a.items():
        assert b[index][0] == true
        other = b[index][1]
        fixed += predicted != true and other == true
        spoiled += predicted == true and other != true
        if (predicted == true) != (other == true):
            examples.append(dict(index=index, true=true, base=predicted, best=other))
    return {"fixed": fixed, "spoiled": spoiled, "examples": examples}


def analyze():
    OUT.mkdir(exist_ok=True)
    setup_tracking()
    mlflow.search_runs(experiment_names=["lr0"]).to_csv(OUT / "mlflow_runs.csv", index=False)
    indexed = {}
    for folder in Path("runs").iterdir():
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        if meta["series"] in {"base_seeds", "final"} and meta["status"] == "completed":
            key = (meta["series"], cfg.get("comparison_variant", "base"), meta["seed"])
            if key in indexed:
                raise ValueError(f"Duplicate formal run: {key}")
            indexed[key] = folder

    def saved(folder):
        info = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        rows = read_csv(folder / "predictions.csv")
        for split in ("val", "test"):
            subset = [row for row in rows if row["split"] == split]
            if subset:
                assert len(subset) == 360
                assert accuracy(subset) == info[f"{split}_acc"]
        return dict(run_id=folder.name, **info)

    baseline = [dict(seed=s, **saved(indexed["base_seeds", "base", s])) for s in range(1, 6)]
    scatter = [row["val_acc"] for row in baseline]
    paired = []
    for seed in range(101, 106):
        base, best = (indexed["final", variant, seed] for variant in ("base", "best"))
        a, b = saved(base), saved(best)
        paired.append(dict(seed=seed, base=a, best=b, delta_val=b["val_acc"] - a["val_acc"],
                           delta_test=b["test_acc"] - a["test_acc"], test=compare(base, best, "test")))
    study = optuna.load_study(study_name=STUDY, storage=DATABASE)
    assert len(study.trials) == 40
    frame = study.trials_dataframe()
    frame.to_csv(OUT / "trials.csv", index=False)
    complete = frame.loc[frame.state == "COMPLETE"]
    pruned = frame.loc[frame.state == "PRUNED"]
    fig, axis = plt.subplots(figsize=(7, 2.1), layout="constrained")
    axis.scatter(complete.number, 100 * complete.value, label="Завершённые", s=16)
    axis.scatter(pruned.number, 100 * pruned.value, label="Остановленные", s=16, marker="x")
    axis.step(complete.number, 100 * complete.value.cummax(), where="post", label="Текущий максимум")
    axis.set(xlabel="Номер trial", ylabel="Точность val, %")
    axis.legend(loc="lower right", fontsize=7)
    axis.grid(alpha=.2)
    fig.savefig(OUT / "search.png", dpi=180)
    plt.close(fig)

    importance = optuna.importance.get_param_importances(study)
    fig, axis = plt.subplots(figsize=(7, 1.8), layout="constrained")
    axis.barh(list(importance)[::-1], list(importance.values())[::-1], color="#2b6880")
    axis.set_xlabel("Относительная важность по Optuna")
    fig.savefig(OUT / "importance.png", dpi=180)
    plt.close(fig)

    times = []
    estimated_saved = 0
    for trial in study.trials:
        epochs = read_csv(Path("runs") / trial.user_attrs["run_id"] / "history.csv")
        elapsed = sum(float(row["epoch_seconds"]) for row in epochs)
        times.append(elapsed)
        if trial.state.name == "PRUNED":
            estimated_saved += elapsed / len(epochs) * (30 - len(epochs))
    summary = {
        "baseline": baseline, "baseline_min": min(scatter), "baseline_median": median(scatter),
        "baseline_max": max(scatter), "baseline_range": max(scatter) - min(scatter),
        "base_pair": compare(indexed["base_seeds", "base", 1], indexed["base_seeds", "base", 2], "val"),
        "paired": paired, "best_trial": study.best_trial.number, "best_val": study.best_value,
        "params": study.best_params, "states": dict(Counter(trial.state.name for trial in study.trials)),
        "epochs": sum(len(trial.intermediate_values) for trial in study.trials),
        "epoch_seconds": sum(times), "estimated_seconds_saved": estimated_saved,
        "best_mean_val": mean(row["best"]["val_acc"] for row in paired),
        "best_mean_test": mean(row["best"]["test_acc"] for row in paired),
    }
    write_json(OUT / "summary.json", summary)
    with mlflow.start_run(run_name="report-figures"):
        mlflow.log_artifacts(str(OUT), artifact_path="report")
    print({key: value for key, value in summary.items() if key not in {"baseline", "paired", "base_pair"}})


if __name__ == "__main__":
    analyze()
