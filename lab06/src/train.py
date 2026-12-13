import os
import time
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
import mlflow.pytorch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class Lab3Model(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def get_dataloaders(cfg):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_ds = datasets.CIFAR10(cfg['data']['data_dir'], train=True, download=True, transform=transform)
    val_ds = datasets.CIFAR10(cfg['data']['data_dir'], train=False, download=True, transform=transform)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=cfg['data']['batch_size'], shuffle=True,
        num_workers=cfg['data']['num_workers'], pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg['data']['batch_size'], shuffle=False,
        num_workers=cfg['data']['num_workers'], pin_memory=pin_mem
    )
    return train_loader, val_loader


def train(cfg_path="lab06/config.yaml"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg['seed'])
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    os.makedirs("lab06/results", exist_ok=True)
    os.makedirs(cfg['system']['save_dir'], exist_ok=True)

    train_loader, val_loader = get_dataloaders(cfg)
    model = Lab3Model(cfg['model']['num_classes']).to(device)
    criterion = nn.CrossEntropyLoss()

    if cfg['training']['optimizer'] == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=cfg['training']['lr'], momentum=cfg['training']['momentum'])
    else:
        optimizer = optim.Adam(model.parameters(), lr=cfg['training']['lr'])

    sched_name = cfg['training']['scheduler']
    if sched_name == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg['training']['step_size'], gamma=cfg['training']['gamma']
        )
    elif sched_name == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['training']['epochs'])
    elif sched_name == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2)
    else:
        scheduler = None

    start_epoch = 0
    if cfg['system']['resume_from'] and os.path.exists(cfg['system']['resume_from']):
        ckpt = torch.load(cfg['system']['resume_from'], map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if scheduler and ckpt['scheduler_state']:
            scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed training from epoch {start_epoch}")

    tracking_uri = cfg['system'].get('tracking_uri', 'file:lab06/results/mlruns')
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg['experiment_name'])

    with mlflow.start_run(run_name=cfg['run_name']):
        mlflow.log_artifact(cfg_path)
        mlflow.log_params({
            "batch_size": cfg['data']['batch_size'],
            "num_workers": cfg['data']['num_workers'],
            "optimizer": cfg['training']['optimizer'],
            "scheduler": sched_name,
            "lr": cfg['training']['lr'],
            "grad_accum": cfg['training']['grad_accum_steps']
        })

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        accum_steps = cfg['training']['grad_accum_steps']
        ckpt_path = os.path.join(cfg['system']['save_dir'], "last.pt")

        for epoch in range(start_epoch, cfg['training']['epochs']):
            model.train()
            t0 = time.time()
            running_loss, correct, total = 0.0, 0, 0
            optimizer.zero_grad()

            prof = None
            if cfg['system']['profile'] and epoch == 0:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if torch.cuda.is_available():
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                prof = torch.profiler.profile(activities=activities, record_shapes=True)
                prof.start()

            for step, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss = loss / accum_steps
                loss.backward()

                if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()

                running_loss += loss.item() * accum_steps * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                if prof:
                    prof.step()

            if prof:
                prof.stop()
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
                trace_path = os.path.join("lab06/results", "trace.json")
                prof.export_chrome_trace(trace_path)
                mlflow.log_artifact(trace_path)

            epoch_time = time.time() - t0
            throughput = total / epoch_time
            train_acc = correct / total
            train_loss = running_loss / total

            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            val_acc = val_correct / val_total

            if scheduler:
                if sched_name == "ReduceLROnPlateau":
                    scheduler.step(val_acc)
                else:
                    scheduler.step()

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "throughput_samples_sec": throughput,
                "lr": optimizer.param_groups[0]['lr']
            }, step=epoch)

            print(
                f"Epoch {epoch + 1}/{cfg['training']['epochs']} | Loss: {train_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | Speed: {throughput:.1f} img/s"
            )

            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict() if scheduler else None
            }, ckpt_path)

        if torch.cuda.is_available():
            peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            mlflow.log_metric("peak_memory_mb", peak_mem_mb)
            print(f"Peak GPU Memory: {peak_mem_mb:.2f} MB")

        if os.path.exists(ckpt_path):
            mlflow.log_artifact(ckpt_path)


if __name__ == "__main__":
    train()