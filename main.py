"""ZSIG Sketchy Ablation Study - Main entry point for training and evaluation."""

import json
import gc
import signal
import argparse
from pathlib import Path
import pdb
import os

import torch
from peft import LoraConfig
import wandb

from src.prepare_dataset.dataset import ZeroShotSketchDataset, SketchDataset
from src.model.builder import ModelBuilder
from src.model.train import ModelTraining
from src.model.evaluator import AdvancedMetrics


def debug_signal_handler(sig, frame):  # pylint: disable=unused-argument
    """
    Interrupts the current execution and opens a pdb prompt 
    at the exact line where the interrupt occurred.
    """
    print("\n[Interrupt] Pausing execution...")
    # This specifically targets the frame that was interrupted
    pdb.Pdb().set_trace(frame)  # pylint: disable=no-member


# Register the SIGINT (Ctrl+C) handler
signal.signal(signal.SIGINT, debug_signal_handler)
os.environ['GITHUB_ACTIONS'] = 'true'

def main():  # pylint: disable=too-many-locals,too-many-statements
    """Main entry point for training and evaluation pipeline."""
    # ==========================================
    # CONFIGURATION & HYPER-PARAMETERS
    # ==========================================

    if os.getenv('GITHUB_ACTIONS') == 'true':
        os.environ["WANDB_MODE"] = "disabled"

    parser = argparse.ArgumentParser(description="ZSIG Sketchy Ablation Study")

    # Define the arguments that match your run_ablations script
    parser.add_argument("--train_model", action="store_true",
                        help="Train oracle model to create checkpoints")
    parser.add_argument("--guidance", type=float, default=5.0,
                        help="CFG strength")
    parser.add_argument("--num_epochs", type=int, default=12,
                        help="Number of training epochs")
    parser.add_argument("--num_train_classes", type=int, default=100,
                        help="Number of training classes")
    parser.add_argument("--adapter_conditioning", type=float, default=0.8,
                        help="Adapter conditioning strength")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--lora_r", type=int, default=64,
                        help="LoRA rank")
    parser.add_argument("--run_name", type=str, default="final_run",
                        help="Run name for wandb")
    parser.add_argument("--proj_name", type=str, default="zsig-sketchy-lora",
                        help="Project name for wandb")

    args = parser.parse_args()
    load_pretrained = not args.train_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8
    num_test_classes = 20

    sd_model = "runwayml/stable-diffusion-v1-5"
    controlnet_checkpoint = "lllyasviel/sd-controlnet-canny"
    adapter_checkpoint = "TencentARC/t2iadapter_sketch_sd15v2"

    wandb.init(
        project=args.proj_name,name=f"{args.run_name}",
        config={
            "learning_rate": args.lr,
            "epochs": args.num_epochs,
            "batch_size": batch_size,
            "lora_rank": args.lora_r,
            "train_classes": args.num_train_classes,
            "test_classes": num_test_classes,
            "model_checkpoint": sd_model,
            "controlnet_checkpoint": controlnet_checkpoint,
            "adapter_checkpoint": adapter_checkpoint,
        }
    )


    data_path = Path("./kaggle_data/sketchy/").resolve()
    photo_dir = f'{data_path}/photo/tx_000100000000'
    sketch_dir = f'{data_path}/sketch/tx_000100000000'
    num_train_classes = args.num_train_classes

    # Load smaller config settings for CI runs to ensure they complete in time
    if os.getenv('GITHUB_ACTIONS') == 'true':
        load_pretrained = True
        photo_dir = f'{data_path}/mini_dataset/photo/tx_000100000000'
        sketch_dir = f'{data_path}/mini_dataset/sketch/tx_000100000000'
        num_train_classes = 1
        num_test_classes = 1


    # ##################  Dataset Preparation #########################
    dataset_obj = ZeroShotSketchDataset(photo_dir=photo_dir,sketch_dir=sketch_dir,device=device)
    train_classes, test_classes = dataset_obj.get_train_test_split(dataset_obj.sketch_dir,
                                                                   n_train=num_train_classes,
                                                                   n_test=num_test_classes)
    train_dataset = SketchDataset(photo_dir=photo_dir,
                                  sketch_dir=sketch_dir,
                                  class_list=train_classes,
                                  device=device)
    test_dataset = SketchDataset(photo_dir=photo_dir,
                                 sketch_dir=sketch_dir,
                                 class_list=test_classes,
                                 device=device)
    # ################################################################

    # ################# Model Building & Training ##################
    base_lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=2*args.lora_r,
        target_modules=["to_k", "to_q", "to_v","to_out.0",
                        "ff.net.0.proj", "ff.net.2",
                        "conv1", "conv2", "conv_shortcut"],
    )
    lora_config = base_lora_config
    model_dtype = torch.float32
    num_epochs = args.num_epochs
    num_samples_per_class = 100
    num_inference_steps = 40

    if os.getenv('GITHUB_ACTIONS') == 'true':
        load_pretrained = False
        model_dtype = torch.float16
        num_epochs = 1
        batch_size = 2
        num_samples_per_class = 1
        num_inference_steps = 1

        ci_lora_config = LoraConfig(
            r=4,
            lora_alpha=2*4,
            target_modules=["to_q", "to_v"],
        )
        lora_config = ci_lora_config

    lora_cfg = lora_config
    saved_controlnet_adapter_dir = Path("./controlnet_adapter-sketch-model").resolve()
    lora_sketch_model_dir = Path("./lora-sketch-model").resolve()
    model_params = {'SD_MODEL': sd_model,
                    'CONTROLNET_CHECKPOINT': controlnet_checkpoint,
                    'ADAPTER_CHECKPOINT': adapter_checkpoint,
                    'SAVED_CONTROLNET': saved_controlnet_adapter_dir,
                    'SAVED_ADAPTER': saved_controlnet_adapter_dir,
                    'SAVED_LORA': lora_sketch_model_dir,
                    'dtype': model_dtype,
                    }
    builder = ModelBuilder(
        model_params,
        device,
        lora_cfg,
        load_pretrained=load_pretrained,
        load_adapter=True,
    )
    builder.print_trainable_parameters()

    if not load_pretrained:
        # Run Training
        trainer = ModelTraining(builder, learning_rate=args.lr,
                                adapter_conditioning=args.adapter_conditioning,
                                guidance=args.guidance)
        trainer.train(train_dataset, val_dataset=test_dataset,
                      load_adapter=True, batch_size=batch_size,
                      num_epochs=num_epochs)

    # #################### Run Evaluation #####################
    # Load the best model checkpoint for evaluation
    if os.getenv('GITHUB_ACTIONS') == 'true':
        del builder
        torch.cuda.empty_cache()
        gc.collect()
        lora_cfg = base_lora_config
        builder = ModelBuilder(
            model_params,
            device,
            lora_cfg,
            load_pretrained=True,
            load_adapter=True,
        )
        builder.print_trainable_parameters()

    builder.unet.eval()
    builder.controlnet_adapter.eval()

    print(f"Evaluating zero-shot performance on: {test_classes}")
    val_timestamp = ''
    run_id = args.run_name + val_timestamp
    metrics = AdvancedMetrics(
        builder,
        run_id=run_id,
        use_timestamp=False,
        generate_custom_samples=True,
        generate_baseline_samples=True,
        test_dataset=test_dataset,
        photo_root=photo_dir,
        adapter_conditioning=args.adapter_conditioning,
        num_samples_per_class=num_samples_per_class,
        device=device,
        num_inference_steps=num_inference_steps,
    )

    score = metrics.evaluate_model(
        test_dataset,
        num_samples=num_samples_per_class,
        guidance=args.guidance,
    )
    _ = metrics.calculate_prdc(
        test_dataset,
        photo_root=photo_dir,
        guidance=args.guidance,
        new_generation=False,
    )

    report_path = f"./ablation_results/final_report_comparison_{args.run_name}.png"
    metrics.save_comparison_grid(score[0], report_path)
    if os.getenv('GITHUB_ACTIONS') != 'true':
        json_path = f"./ablation_results/final_report_{args.run_name}.json"
        with open(json_path, "w", encoding='utf-8') as f:
            json.dump(score[1], f, indent=4)
        print(f"Final Report for {args.run_name}: {score[1]}")

    del builder
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
