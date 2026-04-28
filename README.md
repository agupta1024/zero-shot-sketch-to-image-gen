## Project Structure

# Sketch-to-Photo Synthesis: Zero-Shot Generalization with ControlNet & LoRA

This repository implements a pipeline that converts free-hand sketches into photographic images by combining Stable Diffusion (v1.5), ControlNet/T2I-Adapter for structural guidance, and LoRA adapters for domain-specific appearance.

**Highlights**
- Zero-shot generalization across unseen categories
- Dual-conditioning (structure via ControlNet / texture via LoRA)
- Metrics and evaluation (FID / CLIP / LPIPS) with W&B logging

**Quickstart**

1. Create and activate a Python environment (recommended):

	```bash
	python3 -m venv .venv
	source .venv/bin/activate
	pip install -r requirements.txt
	# or if you use conda
	# conda env create -f environment.yml
	# conda activate <env-name>
	```

2. Run the entry point (training or inference is selected via `main.py` arguments):

	```bash
	python3 main.py
	```

Repository layout (important folders)

- `main.py` — entry point for training / evaluation / inference
- `src/` — model, builder, training and evaluation code
- `prepare_dataset/` — dataset preparation scripts for TU-Berlin / Sketchy
- `generated_samples/` — produced images (baseline and custom LoRA runs)
- `eval_outputs/` — evaluation outputs and fake images used for metrics
- `ablation_results/` — numeric experiment results used in reports
- `lora-sketch-model/`, `controlnet-*-model/` — model weights and adapters

Running experiments

- Experiments are tracked with Weights & Biases (W&B). To enable logging, set `WANDB_API_KEY` in your environment.
- Use `main.py` flags and the project `src/train.py` to configure training hyperparameters. Example configs and runs are present in `wandb/` and `ablation_results/`.

Data

- Original dataset live under `kaggle_data/`.
- Expected layout includes sketch inputs and resized photo collections used for training.

Results & outputs

- Generated images: `generated_samples/` (organized by run and category)
- Evaluation reports and plots: `results/` and `eval_outputs/`

Contact

For questions, run details, or reproducibility requests open an issue or contact the maintainer.
