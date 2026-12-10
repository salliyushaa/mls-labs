import importlib.metadata
import os
import sys

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
    "torch", "torchvision", "torchinfo", "thop", "onnx", "onnxruntime",
    "mlflow", "memory-profiler", "psutil", "codecarbon", "fastapi",
    "uvicorn", "pytest", "httpx", "locust", "requests", "pyarrow",
    "joblib", "tqdm"
]


def main():
    os.makedirs("lab01/results", exist_ok=True)
    lines = [f"Python: {sys.version.split()[0]}"]

    for pkg in PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "NOT INSTALLED"
        lines.append(f"{pkg}=={ver}")

    output = "\n".join(lines)
    print(output)

    with open("lab01/results/versions.txt", "w", encoding="utf-8") as f:
        f.write(output + "\n")


if __name__ == "__main__":
    main()