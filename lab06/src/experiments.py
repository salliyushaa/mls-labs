import copy
import gc
import os
import sys
import mlflow
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import train


def run_with_override(base_cfg, overrides, run_name):
    cfg = copy.deepcopy(base_cfg)
    cfg['run_name'] = run_name
    for section, params in overrides.items():
        if isinstance(params, dict):
            cfg[section].update(params)
        else:
            cfg[section] = params

    os.makedirs("lab06/results", exist_ok=True)
    temp_cfg_path = "lab06/results/temp_config.yaml"
    with open(temp_cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)

    train(temp_cfg_path)

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    last_run = mlflow.last_active_run()
    metrics = last_run.data.metrics
    return {
        "throughput": metrics.get("throughput_samples_sec", 0.0),
        "val_acc": metrics.get("val_acc", 0.0)
    }


def main():
    with open("lab06/config.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg["data"]["num_workers"] = 0

    print("\n=== Running Task 5: Schedulers & Optimizers ===")
    for sched in ["StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"]:
        run_with_override(
            base_cfg,
            {"training": {"optimizer": "Adam", "lr": 0.001, "scheduler": sched, "epochs": 10}},
            run_name=f"Adam_{sched}"
        )

    run_with_override(
        base_cfg,
        {"training": {"optimizer": "SGD", "lr": 0.01, "momentum": 0.9, "scheduler": "CosineAnnealingLR", "epochs": 10}},
        run_name="SGD_momentum_Cosine"
    )

    print("\n=== Running Task 6: Gradient Accumulation ===")
    run_with_override(
        base_cfg,
        {"data": {"batch_size": 256}, "training": {"grad_accum_steps": 1, "epochs": 5}},
        run_name="bs256_accum1"
    )
    run_with_override(
        base_cfg,
        {"data": {"batch_size": 64}, "training": {"grad_accum_steps": 4, "epochs": 5}},
        run_name="bs64_accum4"
    )


if __name__ == "__main__":
    main()