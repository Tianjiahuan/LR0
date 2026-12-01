import argparse

from train import accuracy, load_config, read_csv, require_clean, setup_tracking, train, validate_config


def run_series(mode):
    require_clean()
    setup_tracking()
    base = load_config("configs/base.yaml")
    if mode == "baseline":
        assert accuracy([dict(y_true=x, y_pred=y) for x, y in zip([1, 2, 3, 4], [1, 2, 3, 3])]) == 0.75
        invalid = load_config("configs/base.yaml")
        invalid["train"]["lr"] = -1
        try:
            validate_config(invalid)
        except ValueError as error:
            assert "lr" in str(error)
        else:
            raise AssertionError("Negative lr was accepted")
        first, _ = train(base, "repeat_seed0")
        second, _ = train(base, "repeat_seed0")
        assert (first / "predictions.csv").read_bytes() == (second / "predictions.csv").read_bytes()
        histories = [read_csv(folder / "history.csv") for folder in (first, second)]
        for history in histories:
            for row in history:
                row.pop("epoch_seconds")
        assert histories[0] == histories[1]
        for seed in range(1, 6):
            folder, metrics = train(dict(base, seed=seed), "base_seeds")
            assert accuracy(read_csv(folder / "predictions.csv")) == metrics["val_acc"]
            if seed == 1:
                assert (first / "predictions.csv").read_bytes() != (folder / "predictions.csv").read_bytes()
            print(seed, folder, metrics, flush=True)
    else:
        best = load_config("configs/best.yaml")
        for seed in range(101, 106):
            for name, config in (("base", base), ("best", best)):
                folder, metrics = train(dict(config, seed=seed, comparison_variant=name),
                                        "final", eval_test=True)
                print(name, seed, folder, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "final"))
    run_series(parser.parse_args().mode)
