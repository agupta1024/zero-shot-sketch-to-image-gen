import torch
from peft import LoraConfig
from prepare_dataset.prepare_dataset import ZeroShotSketchDataset, SketchDataset
from model.prepare_model import ModelBuilder
from model.train import ModelTraining
from model.evaluate_model import AdvancedMetrics
from pathlib import Path
import torch
import argparse
import wandb
import json

def print_trainable_parameters(model_builder):
   trainable_params = sum(p.numel() for p in model_builder.get_trainable_params() if p.requires_grad)
   all_params = sum(p.numel() for p in model_builder.unet.parameters()) + \
               sum(p.numel() for p in model_builder.controlnet_base.parameters())
   
   print(f"--- TRAINING STATS ---")
   print(f"Trainable Params: {trainable_params:,d}")
   print(f"Total Params: {all_params:,d}")
   print(f"Training %: {100 * trainable_params / all_params:.2f}%")
def main():
   # ==========================================
   # CONFIGURATION & HYPER-PARAMETERS
   # ==========================================

   # Add Trainable LoRA Adapter to the UNet
   parser = argparse.ArgumentParser(description="Machine Unlearning Ablation Runner")
      
   # Define the arguments that match your run_ablations script
   parser.add_argument("--train_model", action="store_true", help="Train oracle model to create checkpoints")

   args = parser.parse_args()
   if args.train_model:
      load_pretrained = False
   else:
      load_pretrained = True
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

   LORA_RANK = 128
   LEARNING_RATE = 1e-4
   BATCH_SIZE = 8
   NUM_EPOCHS = 80
   NUM_TRAIN_CLASSES = 80
   NUM_TEST_CLASSES = 20

   wandb.init(
      project="zsig-tuberlin-lora",
      config={
         "learning_rate": LEARNING_RATE,
         "epochs": NUM_EPOCHS,
         "batch_size": BATCH_SIZE,
         "lora_rank": LORA_RANK,
         "train_classes": NUM_TRAIN_CLASSES,
         "test_classes": NUM_TEST_CLASSES,
         "model_checkpoint": "runwayml/stable-diffusion-v1-5",
         "controlnet_checkpoint": "lllyasviel/sd-controlnet-scribble",
      }
   )

   DATA_PATH = Path("./kaggle_data/").resolve()
   # 3. Initialize Datasets
   dataset_obj = ZeroShotSketchDataset(
      root_dir=DATA_PATH, 
      device = device
   )
   train_classes, test_classes = dataset_obj.get_train_test_split(dataset_obj.sketch_dir,
                                                                  n_train=NUM_TRAIN_CLASSES,
                                                                  n_test=NUM_TEST_CLASSES)
   train_dataset = SketchDataset(
      root_dir=DATA_PATH, 
      class_list=train_classes,
      device = device
   )
   test_dataset = SketchDataset(
      root_dir=DATA_PATH, 
      class_list=test_classes,
      device = device
   )
   lora_config = LoraConfig(
      r=LORA_RANK,
      lora_alpha=2*LORA_RANK,
      target_modules=["to_k", "to_q", "to_v", "to_out.0", # Attention layers
                     "ff.net.0.proj", "ff.net.2"],
   )
   model_params = {
      'SD_MODEL': "runwayml/stable-diffusion-v1-5",
      'CONTROLNET_CHECKPOINT' : "lllyasviel/sd-controlnet-scribble",
      'SAVED_CONTROLNET' : "./controlnet-sketch-model",
      'SAVED_LORA' : "./lora-sketch-model",
      'dtype' : torch.float32,
   }
   builder = ModelBuilder(model_params, device, lora_config)
   builder.build_baseline_pipe()
   builder.build_custom_pipe(load_pretrained=load_pretrained)
   print_trainable_parameters(builder)

   if not load_pretrained:
      # Run Training
      trainer = ModelTraining(builder, learning_rate=LEARNING_RATE)
      trainer.train(train_dataset, val_dataset=test_dataset, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS)

   # 3. Setup Pipes for Testing
   builder.unet.eval()
   builder.controlnet_base.eval()

   print(f"Evaluating zero-shot performance on: {test_classes}")

   metrics = AdvancedMetrics(builder, device="cuda")
   score = metrics.evaluate_model(test_dataset, './kaggle_data/TUBerlin/ImageResized_ready',num_samples=10)

   metrics.save_comparison_grid(score[0], "final_report_comparison.png")
   print(score[1])

if __name__ == "__main__":
   main()