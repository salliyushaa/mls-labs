# Machine Learning Systems Labs (`mls-labs`)

**Student:** Saliya Komilova  
**Student ID:** 73399  

---

## Lab 6: Training Pipelines, Profiling & Project Proposal

### Overview
This lab restructures model training into a reproducible, YAML-driven PyTorch pipeline integrated with **MLflow** for experiment tracking, **PyTorch Profiler** for bottleneck analysis, checkpointing for fault tolerance, and systematic hyperparameter/system trade-off studies.

### Project Structure
```text
lab06/
├── config.yaml          # Unified YAML configuration (seed, data, model, optimizer, scheduler)
├── train.py             # Reproducible training pipeline with MLflow logging & checkpoint resume
├── experiments.py       # Automated benchmark runner (workers, batch sizes, schedulers, grad accum)
├── workers_plot.png     # Throughput vs. num_workers visualization
└── proposal.md          # Individual Project Proposal (edge deployment constraints)