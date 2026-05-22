import subprocess
import time
import sys
import argparse

def _detect_process_count():
    """Detect a safe process count for accelerate launch."""
    try:
        import torch
        gpu_count = torch.cuda.device_count()
        return max(1, int(gpu_count))
    except Exception:
        return 1

# Format: "Proj Model RunName LR epochs lora_r num_forget_ex oversample"
def build_cmd(run_params, use_accelerate=False, num_processes=None):
    cmd = [sys.executable]
    if use_accelerate:
        if num_processes is None:
            num_processes = _detect_process_count()
        cmd.extend(["-m", "accelerate.commands.launch"])
        cmd.extend(["--num_processes", str(num_processes)])
    cmd.extend([
        "main.py",
        "--guidance", str(run_params[7]),
        "--num_epochs", str(run_params[6]),
        "--num_train_classes", str(run_params[5]),
        "--adapter_conditioning", str(run_params[4]),
        "--lr", str(run_params[3]),
        "--lora_r", str(run_params[2]),
        "--run_name", str(run_params[1]),
        "--proj_name", str(run_params[0]),
    ])
    cmd.append("--train_model")
    return cmd

def launch():
    parser = argparse.ArgumentParser(description="Launch oracle training runs")
    parser.add_argument("--accelerate", action="store_true", help="Run main.py via accelerate launch")
    parser.add_argument("--num_processes", type=int, default=None, help="Accelerate process count")
    args = parser.parse_args()

    # The command to run your script
    ext = '_rank'
    retry_num = 2
    run_params_list = [
                    # [f"zsig-lora{ext}", 'r4',4,1e-4, 0.8, 50, 15, 8.0],
                    # [f"zsig-lora{ext}", 'r16',16,1e-4, 0.8, 50, 15, 8.0],
                    [f"zsig-lora{ext}", 'r64_g8',64,1e-4, 0.8, 50, 15, 8.0],
                    [f"zsig-lora{ext}", 'r64_g1',64,1e-4, 0.8, 50, 15, 1.0],
                    [f"zsig-lora{ext}", 'r64_g18',64,1e-4, 0.8, 50, 15, 18.0],
                    # [f"zsig-lora{ext}", 'r128',128,1e-4, 0.8, 50, 15, 8.0],
                    ]

    for run_params in run_params_list:
        retry_num = 2
        cmd = build_cmd(
            run_params=run_params,
            use_accelerate=args.accelerate,
            num_processes=args.num_processes,
        )
        cmd_str = " ".join(cmd)

        while retry_num:
            # retry_num = retry_num -1
            print(f"\n>>> Launching {cmd_str}...{retry_num}")
            process = subprocess.Popen(cmd)
            process.wait() # Wait for the script to finish or crash

            if process.returncode == 0:
                print(">>> Script finished successfully.")
                break
            else:
                # You can't specifically catch OOM here, but usually, 
                # a crash in a GPU script is OOM-related.
                print(f"\n[!] Script crashed with exit code {process.returncode}.")
                print(">>> Waiting 10 seconds before restarting...")
                time.sleep(10)

if __name__ == "__main__":
    launch()    