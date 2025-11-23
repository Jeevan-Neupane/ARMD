# ARMD Setup

```bash
sudo apt update
sudo apt install -y python3-full
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run:

```bash
python train.py
python evaluate.py
```

Config in `config.yaml` controls data paths and hyperparameters.

## Dataset Structure

Place images under `dataset/` in class subfolders:

```
dataset/
	train/
		AMD/
		Non-AMD/
	val/
		AMD/
		Non-AMD/
	test/
		AMD/
		Non-AMD/
```

Images are binary classified: `AMD` = 1, `Non-AMD` = 0.

## Outputs

Training writes checkpoints to the directory in `paths.output_dir` (default `outputs/`). The best model is saved as `outputs/best_model.pth` and loaded by `evaluate.py` using `paths.checkpoint`.

You can change these paths in `config.yaml` without modifying code.
