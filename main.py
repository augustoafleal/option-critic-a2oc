import argparse
import json
import torch

import train.train as train
import train.train_ppo as train_ppo
import evaluate


def normalize_eta_values(hp):
    eta_max = hp.get("eta_max", 0.1)
    is_advantage_based = bool(hp.get("is_advantage_based"))
    if isinstance(eta_max, list):
        if len(eta_max) == 0:
            raise ValueError("eta_max list cannot be empty.")
        if is_advantage_based:
            return eta_max
        return [eta_max[0]]
    return [eta_max]


def run_training(hp, device):
    if hp.get("agent_name") == "A2OCPPO":
        print("[INFO] Using PPO training loop.")
        train_ppo.run(hp, device)
    elif hp.get("agent_name") == "A2OC":
        print("[INFO] Using A2OC training loop.")
        train.run(hp, device)
    else:
        raise ValueError(f"Unknown agent name: {hp.get('agent_name')}")

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True, help="Path to the config JSON file")
args = parser.parse_args()

with open(args.config, "r") as f:
    hp = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if hp.get("load_model"):
    if hp.get("agent_name") != "A2OC":
        raise ValueError(f"Evaluation mode not enable for agent: {hp.get('agent_name')}")
    eta_values = normalize_eta_values(hp)
    if len(eta_values) > 1:
        print("[WARN] Multiple eta_max values provided. Using the first value for evaluation.")
    hp["eta_max"] = eta_values[0]
    print(f"[INFO] Evaluation mode. Using model from {hp['load_model']}")
    evaluate.run(hp, device)
else:
    print(f"[INFO] Training mode in device {device}.")

    is_advantage_based = bool(hp.get("is_advantage_based"))
    eta_values = normalize_eta_values(hp)
    n_runs = int(hp.get("n_runs", 1))

    if not is_advantage_based:
        if isinstance(hp.get("eta_max"), list):
            print("[WARN] eta_max list ignored because is_advantage_based is false.")
        if n_runs != 1:
            print("[WARN] n_runs ignored because is_advantage_based is false.")
        eta_values = [eta_values[0]]
        n_runs = 1

    total_jobs = len(eta_values) * n_runs
    job_counter = 0

    for eta_max in eta_values:
        for run_idx in range(1, n_runs + 1):
            job_counter += 1
            run_hp = dict(hp)
            run_hp["eta_max"] = eta_max
            run_hp["run_idx"] = run_idx
            run_hp["n_runs"] = n_runs

            if total_jobs > 1:
                run_hp["run_suffix"] = f"eta{eta_max}_run{run_idx}"
                print(
                    f"[INFO] Starting run {job_counter}/{total_jobs} with eta_max={eta_max} "
                    f"(run {run_idx}/{n_runs})."
                )
            else:
                run_hp["run_suffix"] = ""

            run_training(run_hp, device)
