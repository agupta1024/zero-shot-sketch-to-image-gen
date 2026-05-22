import torch
from peft import LoraConfig
from prepare_dataset.dataset import ZeroShotSketchDataset, SketchDataset
from model.builder import ModelBuilder
from model.train import ModelTraining
from model.evaluator import AdvancedMetrics
from pathlib import Path
import torch
import wandb
import argparse
import signal
import pdb
import gc
import json

def debug_signal_handler(sig, frame):
    """
    Interrupts the current execution and opens a pdb prompt 
    at the exact line where the interrupt occurred.
    """
    print("\n[Interrupt] Pausing execution...")
    # This specifically targets the frame that was interrupted
    pdb.Pdb().set_trace(frame)

# Register the SIGINT (Ctrl+C) handler
signal.signal(signal.SIGINT, debug_signal_handler)


def main():
   # ==========================================
   # CONFIGURATION & HYPER-PARAMETERS
   # ==========================================

   parser = argparse.ArgumentParser(description="ZSIG Sketchy Ablation Study")
      
   # Define the arguments that match your run_ablations script
   parser.add_argument("--train_model", action="store_true", help="Train oracle model to create checkpoints")
   parser.add_argument("--num_epochs", type=int, default=12, help="Number of training epochs")
   parser.add_argument("--num_train_classes", type=int, default=50, help="Number of training classes")
   parser.add_argument("--adapter_conditioning", type=float, default=0.8, help="Adapter conditioning strength (0.0 means no adapter)")
   parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
   parser.add_argument("--lora_r", type=int, default=64, help="LoRA rank")
   parser.add_argument("--run_name", type=str, default="default_run", help="Run name for wandb")
   parser.add_argument("--proj_name", type=str, default="zsig-sketchy-lora", help="Project name for wandb")

   args = parser.parse_args()
   if args.train_model:
      load_pretrained = False
   else:
      load_pretrained = True
   
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

   LORA_RANK = args.lora_r
   LEARNING_RATE = args.lr
   BATCH_SIZE = 8
   NUM_EPOCHS = args.num_epochs
   NUM_TRAIN_CLASSES = args.num_train_classes
   NUM_TEST_CLASSES = 20

   SD_MODEL = "runwayml/stable-diffusion-v1-5"
   CONTROLNET_CHECKPOINT = "lllyasviel/sd-controlnet-canny"
   ADAPTER_CHECKPOINT = "TencentARC/t2iadapter_sketch_sd15v2"

   wandb.init(
      project=args.proj_name,
      name=f"{args.run_name}",
      config={
         "learning_rate": LEARNING_RATE,
         "epochs": NUM_EPOCHS,
         "batch_size": BATCH_SIZE,
         "lora_rank": LORA_RANK,
         "train_classes": NUM_TRAIN_CLASSES,
         "test_classes": NUM_TEST_CLASSES,
         "model_checkpoint": SD_MODEL,
         "controlnet_checkpoint": CONTROLNET_CHECKPOINT,
      }
   )

   # ##################  Dataset Preparation #########################
   DATA_PATH = Path("./kaggle_data/").resolve()
   photo_dir = f'{DATA_PATH}/sketchy/photo/tx_000100000000'
   sketch_dir = f'{DATA_PATH}/sketchy/sketch/tx_000100000000'

   dataset_obj = ZeroShotSketchDataset(
      photo_dir=photo_dir,
      sketch_dir=sketch_dir,
      device = device
   )
   train_classes, test_classes = dataset_obj.get_train_test_split(dataset_obj.sketch_dir,
                                                                  n_train=NUM_TRAIN_CLASSES,
                                                                  n_test=NUM_TEST_CLASSES)
   train_dataset = SketchDataset(
      photo_dir=photo_dir,
      sketch_dir=sketch_dir,
      class_list=train_classes,
      device = device
   )
   test_dataset = SketchDataset(
      photo_dir=photo_dir,
      sketch_dir=sketch_dir,
      class_list=test_classes,
      device = device
   )
   ################################################################

   # ################# Model Building & Training ##################
   lora_config = LoraConfig(
      r=LORA_RANK,
      lora_alpha=2*LORA_RANK,
      target_modules=["to_k", "to_q", "to_v", "to_out.0",
                     "ff.net.0.proj", "ff.net.2",
                     "conv1", "conv2", "conv_shortcut"],
   )
   model_params = {
      'SD_MODEL': SD_MODEL,
      'CONTROLNET_CHECKPOINT' : CONTROLNET_CHECKPOINT,
      'ADAPTER_CHECKPOINT' : ADAPTER_CHECKPOINT,
      'SAVED_CONTROLNET' : "./controlnet_adapter-sketch-model",
      'SAVED_ADAPTER' : "./controlnet_adapter-sketch-model",
      'SAVED_LORA' : "./lora-sketch-model",
      'dtype' : torch.float32,
   }
   builder = ModelBuilder(model_params, device, lora_config, load_pretrained=load_pretrained, load_adapter=True)
   builder.print_trainable_parameters()

   if not load_pretrained:
      # Run Training
      trainer = ModelTraining(builder, learning_rate=LEARNING_RATE)
      trainer.train(train_dataset, val_dataset=test_dataset, load_adapter=True, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS)

   # #################### Run Evaluation #####################
   builder.unet.eval()
   builder.controlnet_adapter.eval()

   print(f"Evaluating zero-shot performance on: {test_classes}")
   run_id = args.run_name + '_20260401_162324'
   metrics = AdvancedMetrics(builder, run_id=run_id, use_timestamp = False,
                 generate_custom_samples=True,
                 generate_baseline_samples=True,
                 test_dataset=test_dataset, photo_root=photo_dir, 
                 adapter_conditioning=args.adapter_conditioning,
                 num_samples_per_class=100,
                 device=device)

   score = metrics.evaluate_model(test_dataset, photo_dir, num_samples=100)
   per_label_prdc = metrics.calculate_prdc(test_dataset, photo_root=photo_dir,
                                  new_generation=False)

   metrics.save_comparison_grid(score[0], f"./ablation_results/final_report_comparison_{args.run_name}.png")
   with open(f"./ablation_results/final_report_{args.run_name}.json", "w") as f:
      json.dump(score[1], f, indent=4)
   print(f"Final Report for {args.run_name}: {score[1]}")
   
   
   del builder
   torch.cuda.empty_cache()
   gc.collect()

if __name__ == "__main__":
   main()