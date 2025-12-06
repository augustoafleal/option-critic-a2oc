import argparse
import json
import torch

import train.train as train
import train.train_ppo as train_ppo
import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True, help="Path to the config JSON file")
args = parser.parse_args()

with open(args.config, "r") as f:
    hp = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if hp.get("load_model"):
    if hp.get("agent_name") != "A2OC":
        raise ValueError(f"Evaluation mode not enable for agent: {hp.get('agent_name')}")
    print(f"[INFO] Evaluation mode. Using model from {hp['load_model']}")
    evaluate.run(hp, device)
else:
    print(f"[INFO] Training mode in device {device}.")
    if hp.get("agent_name") == "A2OCPPO":
        print("[INFO] Using PPO training loop.")
        train_ppo.run(hp, device)
    elif hp.get("agent_name") == "A2OC":
        print("[INFO] Using A2OC training loop.")
        train.run(hp, device)
    else:
        raise ValueError(f"Unknown agent name: {hp.get('agent_name')}")
