import argparse
import copy
from pathlib import Path

import mlflow
import optuna
import yaml

from train import load_config, require_clean, setup_tracking, train

DATABASE = "sqlite:///optuna.db"
STUDY = "lr0_search"


def search(limit):
    require_clean()
    setup_tracking()
    base = load_config("configs/base.yaml")
    space = load_config("configs/search.yaml")
    study = optuna.create_study(
        study_name=STUDY, storage=DATABASE, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    def objective(trial):
        config = copy.deepcopy(base)
        config["model"].update(
            n_layers=trial.suggest_int("n_layers", *space["n_layers"]),
            hidden=trial.suggest_int("hidden", *space["hidden"], log=True),
            dropout=trial.suggest_float("dropout", *space["dropout"]),
        )
        config["train"].update(
            lr=trial.suggest_float("lr", *space["lr"], log=True),
            weight_decay=trial.suggest_float("weight_decay", *space["weight_decay"], log=True),
            batch_size=trial.suggest_categorical("batch_size", space["batch_size"]),
        )
        folder, metrics = train(config, "optuna", trial=trial)
        trial.set_user_attr("run_id", folder.name)
        if metrics is None:
            raise optuna.TrialPruned()
        return metrics["val_acc"]

    remaining = limit - len(study.trials)
    if remaining > 0:
        with mlflow.start_run(run_id=study.user_attrs.get("mlflow_parent"), run_name=STUDY) as parent:
            study.set_user_attr("mlflow_parent", parent.info.run_id)
            study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(FloatingPointError,))
    if len(study.trials) == 40:
        params = study.best_params
        for section in ("model", "train"):
            base[section].update({key: value for key, value in params.items() if key in base[section]})
        Path("configs/best.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    print(f"{len(study.trials)} trials; best #{study.best_trial.number}: {study.best_value:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, choices=(10, 40), default=40)
    search(parser.parse_args().total)
