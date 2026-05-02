## Project Structure

# Fine-Tuning the Imagination: LoRA for Zero-Shot Sketch-to-Photo Synthesis

This repository provides the framework for achieving high-fidelity, zero-shot sketch-to-photo synthesis using high-rank LoRA adaptation ($r=64$) on Stable Diffusion v1.5.

**Highlights**
- High-Rank Structural Control: Leverages LoRA rank $r=64$ to enforce strict geometric adherence to human-drawn sketches.
- Zero-Shot Generalisation: Evaluated on 20 unseen categories from the Sketchy Database.
- Dual-conditioning (structure via T2I-Adapter / texture via LoRA)
- Metrics and evaluation (FID / CLIP / LPIPS) with W&B logging

**Quickstart**

1: Clone Repository

```bash
git clone https://github.com/UCL-ELEC0135/new-assignment-agupta1024.git path/to/project
cd path/to/project
```

2. Create and activate a Python environment (recommended):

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
	python3 main.py --train_model
 	# Only in GitHub CI runs
	# python3 main.py
	```

Repository layout (important folders)

```
new-assignment-agupta1024/
│
├── main.py                          # entry point for training / evaluation / inference
├── requirements.txt                 # Python package dependencies
├── environment.yml                  # Conda environment specification
│
├── src/
│   ├── model/                       # model builder, training, evaluation and inference code
│   │	├── builder.py
│   │	├── train.py
│   │	├── evaluator.py
│   │	└── inference.py
│   └── prepare_dataset              # dataset preparation scripts for Sketchy
│   	└── dataset.py
├── lora-sketch-model/               # LoRA model weights
├── controlnet_adapter-sketch-model/ # Adapter weights
└── kaggle_data/sketchy              
	├── mini_dataset                 # mini-dataset stored for CI runs
	├── photo/tx_000100000000        # expected complete dataset from Sketchy (used in runs)
	└── sketch/tx_000100000000        
```

Data

- [Sketchy](https://www.kaggle.com/datasets/dhananjayapaliwal/fulldataset/data).

Results & outputs

- Generated images: `generated_samples/` (organized by run and category)
- Evaluation reports and plots: `results/` and `eval_outputs/`

Contact

For questions, run details, or reproducibility requests open an issue or contact the maintainer.
