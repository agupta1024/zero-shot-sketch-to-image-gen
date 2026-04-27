# Sketch-to-Photo Synthesis: Zero-Shot Generalization with ControlNet & LoRA

This project implements a generative pipeline designed to transform free-hand sketches into high-fidelity photographic images. By combining **Stable Diffusion 1.5** with a **T2I-Adapter** for structural guidance and a **LoRA (Low-Rank Adaptation)** for domain-specific texture synthesis, the model achieves significant improvements in structural fidelity and perceptual realism.

## Key Features
* **Zero-Shot Generalization:** Trained on a subset of the Sketchy dataset and evaluated on completely unseen categories.
* **Dual-Conditioning:** Uses T2I-Adapter to lock the geometry and LoRA to inject photographic materials (FID/LPIPS/CLIP).
* **Dynamic Prompt Engineering:** Automated "Complex Prompt" generation to enhance texture synthesis during training.
* **W&B Integration:** Full experiment tracking, loss curves, and visual evolution logging.

---

## Project Structure

```text
├── data/
│   ├── png_ready/           # TU-Berlin Sketches (Input)
│   └── imageresized_ready/  # TU-Berlin Photos (Ground Truth Distribution)
├── models/
│   ├── builder.py           # ModelBuilder: Assembles the SD + ControlNet + PEFT pipeline
│   ├── evaluator.py         # Metrics: FID, CLIP, SSIM, and LPIPS implementation
│   └── train.py             # ModelTraining: Custom Diffusion training loop with WandB
├── prepare_dataset/
│   └── dataset.py           # TUBerlinPromptDataset with dynamic templating
├── checkpoints/             # Saved LoRA adapters and ControlNet weights
├── main.py                  # Entry point for training and evaluation
└── README.md                # Project documentation