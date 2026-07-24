# Contributing

Thanks for helping improve LLaVA-prior.

## Development Setup

Install the package in editable mode after creating a Python environment:

```bash
pip install -e .
```

Model checkpoints, SAM checkpoints, and datasets should stay outside the git
repository. Put local paths in shell scripts or your own launcher files.

## Checks

Before opening a pull request, run the lightweight checks that do not require
model weights:

```bash
python -m py_compile infer.py run_batch.py llava/inference/*.py tools/evaluate_miou.py
bash -n scripts/*.sh
python infer.py --help
python run_batch.py --help
```

For behavior changes, include the dataset split, command, GPU type, batch size,
and mIoU/pixel accuracy when available.

## Style

- Keep inference logic in `llava/inference/`.
- Keep reusable evaluation utilities in `tools/`.
- Keep generated masks, logs, checkpoints, and datasets out of git.
- Prefer small, reproducible smoke tests before full dataset runs.
