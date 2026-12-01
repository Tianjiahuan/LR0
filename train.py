import argparse
import csv
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch
import yaml
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from prepare import MANIFEST, SPLIT, split_hash, validate


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def require_clean():
    if git("status", "--porcelain"):
        raise RuntimeError("Commit all non-ignored changes before a formal run.")


def setup_tracking():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    from mlflow import MlflowClient
    client = MlflowClient()
    experiment = client.get_experiment_by_name("lr0")
    if experiment is None:
        client.create_experiment("lr0", artifact_location="mlartifacts")
    mlflow.set_experiment("lr0")


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def validate_config(config):
    model, train, runtime = (config[key] for key in ("model", "train", "runtime"))
    if not math.isfinite(train["lr"]) or train["lr"] <= 0:
        raise ValueError("lr must be a finite positive number")
    if (train["epochs"] != 30 or train["batch_size"] < 1
            or not math.isfinite(train["weight_decay"]) or train["weight_decay"] < 0
            or model["n_layers"] < 1 or model["hidden"] < 1 or not 0 <= model["dropout"] < 1
            or runtime["device"] != "cpu" or runtime["num_threads"] < 1
            or config["split_seed"] != 0):
        raise ValueError("Invalid model, training, runtime, or split settings")


def accuracy(rows):
    return sum(int(row["y_true"]) == int(row["y_pred"]) for row in rows) / len(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def evaluate(network, features, targets, indices, name):
    network.eval()
    with torch.no_grad():
        logits = network(features[indices])
        loss = nn.functional.cross_entropy(logits, targets[indices]).item()
        predicted = logits.argmax(dim=1).tolist()
    rows = [
        {"split": name, "index": index, "y_true": int(targets[index]), "y_pred": value}
        for index, value in zip(indices, predicted)
    ]
    return loss, rows


def train(config, series, *, eval_test=False, trial=None, debug=False):
    validate_config(config)
    if not debug:
        require_clean()
    seed = config["seed"]
    config = dict(config, eval_test=eval_test)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    digest = split_hash()
    if digest != manifest["files"]["data/split.json"]["sha256"]:
        raise ValueError("split.json differs from its manifest")

    run_id = uuid.uuid4().hex
    folder = Path("runs") / run_id
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    packages = ["torch", "scikit-learn", "optuna", "mlflow", "numpy", "PyYAML"]
    metadata = {
        "run_id": run_id, "series": series, "status": "running", "started_at": utc(),
        "commit": git("rev-parse", "HEAD"), "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in packages},
        "device": "cpu", "num_threads": config["runtime"]["num_threads"],
        "seed": seed, "split_sha256": digest, "trial": trial.number if trial else None,
    }
    meta_path = folder / "metadata.json"
    write_json(meta_path, metadata)

    with mlflow.start_run(run_name=run_id, nested=trial is not None) as tracking:
        metadata["mlflow_run_id"] = tracking.info.run_id
        tags = {key: metadata[key] for key in ("commit", "series", "seed", "run_id")}
        if trial is not None:
            tags["trial"] = trial.number
        mlflow.set_tags(tags)
        params = {"seed": seed, "split_seed": config["split_seed"], "eval_test": eval_test}
        for section in ("model", "train", "runtime"):
            params.update({f"{section}.{key}": value for key, value in config[section].items()})
        mlflow.log_params(params)
        try:
            metrics = fit(config, folder, trial)
        except optuna.TrialPruned:
            metadata.update(status="completed", trial_state="PRUNED")
            mlflow.set_tag("state", "PRUNED")
            return folder, None
        except BaseException:
            metadata.update(status="failed", error=traceback.format_exc())
            mlflow.set_tag("state", "FAIL")
            raise
        else:
            metadata.update(status="completed")
            if trial is not None:
                metadata["trial_state"] = "COMPLETE"
                mlflow.set_tag("state", "COMPLETE")
            mlflow.log_metrics(metrics)
            return folder, metrics
        finally:
            metadata["ended_at"] = utc()
            write_json(meta_path, metadata)
            mlflow.log_artifacts(str(folder))


def fit(config, folder, trial):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["runtime"]["num_threads"])
    torch.use_deterministic_algorithms(True)
    features, labels = load_digits(return_X_y=True)
    parts = json.loads(SPLIT.read_text(encoding="utf-8"))
    validate(parts, labels)
    features = torch.tensor(features / 16, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)

    specification, settings = config["model"], config["train"]
    layers = []
    width = 64
    for _ in range(specification["n_layers"]):
        layers.extend([nn.Linear(width, specification["hidden"]), nn.ReLU(),
                       nn.Dropout(specification["dropout"])])
        width = specification["hidden"]
    network = nn.Sequential(*layers, nn.Linear(width, 10))
    opt = torch.optim.Adam(network.parameters(), lr=settings["lr"],
                           weight_decay=settings["weight_decay"])
    indices = parts["train"]
    loader = DataLoader(TensorDataset(features[indices], targets[indices]),
                        batch_size=settings["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    fields = ["epoch", "train_loss", "val_loss", "val_acc", "epoch_seconds"]
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as history:
        writer = csv.DictWriter(history, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            start = time.perf_counter()
            network.train()
            total_loss = 0.0
            for x, y in loader:
                opt.zero_grad()
                loss = nn.functional.cross_entropy(network(x), y)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(y)
            val_loss, rows = evaluate(network, features, targets, parts["val"], "val")
            metrics = {"train_loss": total_loss / len(indices), "val_loss": val_loss,
                       "val_acc": accuracy(rows), "epoch_seconds": time.perf_counter() - start}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError("Non-finite epoch metric")
            writer.writerow(dict(epoch=epoch, **metrics))
            history.flush()
            mlflow.log_metrics({f"epoch_{key}": value for key, value in metrics.items()}, step=epoch)
            if trial is not None:
                trial.report(metrics["val_acc"], step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    if config["eval_test"]:
        _, test_rows = evaluate(network, features, targets, parts["test"], "test")
        rows.extend(test_rows)
    predictions = folder / "predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "index", "y_true", "y_pred"])
        writer.writeheader()
        writer.writerows(rows)
    saved = read_csv(predictions)
    epochs = read_csv(folder / "history.csv")
    result = {"val_acc": accuracy([row for row in saved if row["split"] == "val"]),
              "val_loss": float(epochs[-1]["val_loss"]),
              "train_seconds": sum(float(row["epoch_seconds"]) for row in epochs)}
    if config["eval_test"]:
        result["test_acc"] = accuracy([row for row in saved if row["split"] == "test"])
    write_json(folder / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--series", default="manual")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    validate_config(config)
    if not args.debug:
        require_clean()
    setup_tracking()
    folder, metrics = train(config, args.series, eval_test=args.eval_test, debug=args.debug)
    print(folder, metrics)
