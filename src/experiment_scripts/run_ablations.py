"""ZSIG Sketchy Ablation Study - Main entry point for training and evaluation."""
import gc
import json
import signal
import argparse
from pathlib import Path
import pdb

import torch
from peft import LoraConfig

from prepare_dataset.dataset import ZeroShotSketchDataset, SketchDataset
from model.builder import ModelBuilder
from model.evaluator import AdvancedMetrics
from model.inference import GenerateImages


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


def main():  # pylint: disable=too-many-locals
    """Main entry point for training and evaluation pipeline."""
    # ==========================================
    # CONFIGURATION & HYPER-PARAMETERS
    # ==========================================
    parser = argparse.ArgumentParser(description="ZSIG Sketchy Ablation Study")

    # Define the arguments that match your run_ablations script
    parser.add_argument("--num_train_classes", type=int, default=100,
                        help="Number of training classes")
    parser.add_argument("--guidance", type=float, default=5.0,
                        help="CFG ")
    parser.add_argument("--adapter_conditioning", type=float, default=0.8,
                        help="Adapter conditioning strength")
    parser.add_argument("--lora_r", type=int, default=64,
                        help="LoRA rank")
    parser.add_argument("--run_name", type=str, default="default_run",
                        help="Run name for wandb")
    parser.add_argument("--proj_name", type=str, default="zsig-sketchy-lora",
                        help="Project name for wandb")

    args = parser.parse_args()
    load_pretrained = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8
    num_test_classes = 20

    sd_model = "runwayml/stable-diffusion-v1-5"
    controlnet_checkpoint = "lllyasviel/sd-controlnet-canny"
    adapter_checkpoint = "TencentARC/t2iadapter_sketch_sd15v2"

    # ##################  Dataset Preparation #########################
    data_path = Path("./kaggle_data/").resolve()
    photo_dir = f'{data_path}/sketchy/photo/tx_000100000000'
    sketch_dir = f'{data_path}/sketchy/sketch/tx_000100000000'

    dataset_obj = ZeroShotSketchDataset(photo_dir=photo_dir,sketch_dir=sketch_dir,device=device)
    train_classes, test_classes = dataset_obj.get_train_test_split(dataset_obj.sketch_dir,
                                                                   n_train=args.num_train_classes,
                                                                   n_test=num_test_classes)
    train_dataset = SketchDataset(photo_dir=photo_dir,
                                  sketch_dir=sketch_dir,
                                  class_list=train_classes,
                                  device=device)
    # test_classes = ['motorcycle','lobster', 'jack-o-lantern',
    #                 'owl', 'hat']
    test_dataset = SketchDataset(photo_dir=photo_dir,
                                 sketch_dir=sketch_dir,
                                 class_list=test_classes,
                                 device=device)
    # ################################################################

    # ################# Model Building & Training ##################
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=2*args.lora_r,
        target_modules=["to_k", "to_q", "to_v","to_out.0",
                        "ff.net.0.proj", "ff.net.2",
                        "conv1", "conv2", "conv_shortcut"],
    )
    model_params = {'SD_MODEL': sd_model,
                    'CONTROLNET_CHECKPOINT': controlnet_checkpoint,
                    'ADAPTER_CHECKPOINT': adapter_checkpoint,
                    'SAVED_CONTROLNET': "./controlnet_adapter-sketch-model",
                    'SAVED_ADAPTER': "./controlnet_adapter-sketch-model",
                    'SAVED_LORA': "./lora-sketch-model",
                    'dtype': torch.float32,
                    }
    builder = ModelBuilder(model_params, device, lora_cfg,
                           load_pretrained=load_pretrained,load_adapter=True)
    builder.print_trainable_parameters()

    # #################### Run Evaluation #####################
    builder.unet.eval()
    builder.controlnet_adapter.eval()

    print(f"Evaluating zero-shot performance on: {test_classes}")
   #  val_timestamp = '_20260401_162324'
    val_timestamp = ''
    run_id = args.run_name + val_timestamp
    # cfg_scales = [1.0, 3.0, 5.0, 8.0, 10.0, 18.0]
    # for guidance in cfg_scales:
    #     print(f"Evaluating with guidance scale: {guidance}")
    #     metrics = AdvancedMetrics(builder, run_id=f"cfg_{guidance}", use_timestamp=False,
    #                             generate_custom_samples=True,generate_baseline_samples=False,
    #                             test_dataset=test_dataset, photo_root=photo_dir,
    #                             adapter_conditioning=args.adapter_conditioning,
    #                             guidance=guidance, num_samples_per_class=100,device=device)

    #     score = metrics.evaluate_model(test_dataset, num_samples=100, guidance=guidance)
    #     # _ = metrics.calculate_prdc(test_dataset, photo_root=photo_dir,
    #     #                         guidance=guidance, new_generation=False)
    #     report_path = f"./ablation_results/final_report_comparison_cfg_{guidance}.png"
    #     metrics.save_comparison_grid(score[0], report_path)
    #     json_path = f"./ablation_results/final_report_cfg_{guidance}.json"
    #     with open(json_path, "w", encoding='utf-8') as f:
    #         json.dump(score[1], f, indent=4)
    #     print(f"Final Report for cfg_{guidance}: {score[1]}")

    ac_scales = [0.8]
    for adapter_conditioning in ac_scales:
        print(f"Evaluating with adapter conditioning: {adapter_conditioning}")
        metrics = AdvancedMetrics(builder, run_id=f"sketch_invert_bitwise", use_timestamp=False,
                                generate_custom_samples=False,generate_baseline_samples=False,
                                test_dataset=test_dataset, photo_root=photo_dir,
                                adapter_conditioning=adapter_conditioning,calculate_metrics=False,
                                guidance=args.guidance, num_samples_per_class=5,device=device, 
                                use_canny=False)

        # score = metrics.evaluate_model(test_dataset, num_samples=100, guidance=args.guidance)
        prdc_score = metrics.calculate_prdc(test_dataset, photo_root=photo_dir,
                                guidance=args.guidance, new_generation=False, for_custom=True, for_baseline=False)
        # print(f"PRDC Score for sketch_invert_bitwise: {prdc_score}")
        json_path = f"./ablation_results/report_sketch_invert_bitwise.json"
        with open(json_path, "w", encoding='utf-8') as f:
            json.dump(prdc_score, f, indent=4)
        # report_path = f"./ablation_results/final_report_ac_{adapter_conditioning}.png"
        # metrics.save_comparison_grid(score[0], report_path)
        # json_path = f"./ablation_results/final_report_ac_{adapter_conditioning}.json"
        # with open(json_path, "w", encoding='utf-8') as f:
        #     json.dump(score[1], f, indent=4)
        # print(f"Final Report for ac_{adapter_conditioning}: {score[1]}")

    # prompts = ["{label}", "a photo of a {label}", ""]
    # for num, prompt in enumerate(prompts):
    #     print(f"Evaluating with prompt: {prompt}")
    #     metrics = AdvancedMetrics(builder, run_id=f"prompt_{num}", use_timestamp=False,
    #                             generate_custom_samples=True,generate_baseline_samples=False,
    #                             test_dataset=test_dataset, photo_root=photo_dir,
    #                             adapter_conditioning=args.adapter_conditioning,
    #                             guidance=args.guidance, num_samples_per_class=100,device=device)

    #     score = metrics.evaluate_model(test_dataset, num_samples=100, guidance=args.guidance)
    #     # _ = metrics.calculate_prdc(test_dataset, photo_root=photo_dir,
    #     #                         guidance=args.guidance, new_generation=False)
    #     report_path = f"./ablation_results/final_report_comparison_prompt_{prompt.replace(' ', '_')}.png"
    #     metrics.save_comparison_grid(score[0], report_path)
    #     json_path = f"./ablation_results/final_report_prompt_{prompt.replace(' ', '_')}.json"
    #     with open(json_path, "w", encoding='utf-8') as f:
    #         json.dump(score[1], f, indent=4)
    #     print(f"Final Report for prompt_{prompt}: {score[1]}")    
    
    del builder
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
