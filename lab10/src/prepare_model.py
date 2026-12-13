import json
import os
import random
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FashionMNISTCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    set_seed(SEED)
    os.makedirs("lab10/results", exist_ok=True)
    os.makedirs("lab10/logs", exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_ds = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST("data", train=False, download=True, transform=transform)

    # Обучаем компактную модель (20,000 сэмплов, 4 эпохи) для стабильной точности ~88-89%
    train_sub = Subset(train_ds, range(20000))
    train_loader = DataLoader(train_sub, batch_size=64, shuffle=True, num_workers=0)

    model = FashionMNISTCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(4):
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    onnx_path = "lab10/results/fashion_mnist_model.onnx"
    dummy_input = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )

    # Фиксируем 1,000 тестовых изображений для регрессионного теста CI (легковесный .npz для Git)
    test_images = []
    test_labels = []
    for i in range(1000):
        img, lbl = test_ds[i]
        test_images.append(img.squeeze(0).numpy().astype(np.float32))
        test_labels.append(int(lbl))
    test_images = np.stack(test_images, axis=0)  # (1000, 28, 28)
    test_labels = np.array(test_labels, dtype=np.int64)
    np.savez_compressed("lab10/results/test_1000.npz", images=test_images, labels=test_labels)

    # Сохраняем эталонное распределение средних яркости пикселей (1,000 сэмплов) для KS-теста и PSI
    ref_means = test_images.mean(axis=(1, 2)).astype(np.float32)
    np.save("lab10/results/reference_means.npy", ref_means)

    # Проверяем baseline accuracy через ONNX Runtime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    logits = sess.run(None, {"input": test_images[:, None, :, :]})[0]
    preds = np.argmax(logits, axis=1)
    baseline_acc = float(np.mean(preds == test_labels))
    threshold = round(baseline_acc - 0.02, 4)

    meta = {
        "model_artifact": onnx_path,
        "input_shape": [1, 28, 28],
        "input_dtype": "float32",
        "input_range": [-1.0, 1.0],
        "output_classes": 10,
        "baseline_accuracy_1000": round(baseline_acc, 4),
        "regression_threshold": threshold,
    }
    with open("lab10/results/model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Exported {onnx_path}")
    print(f"Baseline Accuracy (1,000 test images): {baseline_acc:.4f} | CI Threshold: {threshold:.4f}")


if __name__ == "__main__":
    main()