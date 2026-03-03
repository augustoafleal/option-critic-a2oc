# A2OC-PPO: Advantage Actor-Option-Critic with PPO

This project implements a custom hierarchical reinforcement learning agent combining the **Options Framework** with **A2OC** and **Proximal Policy Optimization (PPO)**.  
The agent learns **intra-option policies**, **termination functions**, and a **critic**, while training on both **Atari** and **classic Gymnasium environments** using vectorized environments.

> **Note:** PPO-based updates (A2OCPPO) are under implementation and may not be fully stable yet.

## Features
- Option-based hierarchical reinforcement learning  
- Frame-based training loop for Atari environments  
- Multi-environment parallel training support  
- Linear epsilon decay and adaptive alpha scheduling  
- Logging of rewards, losses, option lengths, and other training statistics  
- Automatic model saving  

## Supported Algorithms / Factory

The project uses a factory pattern to instantiate agents. The following algorithms are available:

| Algorithm  | Class         | Description |
|-----------|---------------|-------------|
| A2OC      | `A2OC`        | Advantage Actor-Option-Critic without PPO, learns intra-option policies, termination functions, and critic. |
| A2OCPPO   | `A2OCPPO`     | Advantage Actor-Option-Critic with PPO updates, uses mini-batch PPO-style optimization for actor, critic, and termination networks. |

**Usage via Factory:**

```python
from algos.A2OCFactory import A2OCFactory

agent = A2OCFactory.create(
    agent_name="A2OC",
    n_features=4,
    n_actions=6,
    device=device,
    critic_lr=0.0007,
    actor_lr=0.0007,
    termination_lr=0.0007,
    n_envs=16,
    n_options=8,
    atari_mode=True,
)
```

## Project Structure

- `algos/` — Implementation of A2OC, PPO logic, losses, option policies, termination network  
- `util/` — Environment helpers, Atari preprocessing, logging utilities  
- `main.py` — Main training script  
- `models/` — Saved neural network weights  
- `logs/` — Training and episode CSV logs  

## Hyperparameters

The following table summarizes key hyperparameters. Some parameters are specific to **Atari**, others to **classic Gymnasium**, and some apply to PPO-based agents.

| Hyperparameter       | Algorithm(s)        | Description |
|---------------------|------------------|-------------|
| `env_name`          | All               | Gymnasium environment ID |
| `agent_name`        | All               | "A2OC" or "A2OCPPO" |
| `atari_mode`        | All               | If True, use Atari preprocessing and frame-based inputs |
| `is_atari_fire_reset_env` | A2OC, A2OCPPO | If True, use FireReset wrapper for Atari |
| `n_envs`            | All               | Number of parallel environments |
| `n_steps_per_update`| All               | Number of steps per update (per environment) |
| `gamma`             | All               | Discount factor for rewards |
| `lam`               | All               | GAE lambda parameter |
| `ent_coef`          | All               | Entropy regularization coefficient |
| `actor_lr`          | All               | Learning rate for actor network |
| `critic_lr`         | All               | Learning rate for critic network |
| `termination_lr`    | All               | Learning rate for termination network |
| `n_options`         | All               | Number of options in the agent |
| `max_episode_steps` | All               | Maximum steps per episode |
| `frame_skip`        | Atari only        | Number of frames to skip in Atari environments |
| `stack_size`        | Atari only        | Number of frames stacked as input |
| `render_mode`       | All               | Gymnasium render mode (None, "rgb_array", etc.) |
| `load_model`        | All               | Path to pretrained model to load |
| `is_advantage_based`| All               | Whether termination advantage-based updates are used |
| `eta_min` / `eta_max` | All             | Min/max eta for termination advantage calculation |
| `n_runs`            | All               | Number of runs per eta_max when advantage-based is enabled |
| `termination_regularizer` | All          | Regularization term for termination loss |
| `target_frames`     | Atari only        | Number of frames to train for Atari environments |
| `target_episodes`   | Classic only      | Number of episodes to train for classic Gymnasium environments |
| `ppo_epochs`        | A2OCPPO           | Number of PPO epochs per update |
| `clip_epsilon`      | A2OCPPO           | PPO clipping parameter |
| `minibatch_size`    | A2OCPPO           | PPO minibatch size |
| `value_clip`        | A2OCPPO           | Value function clipping for PPO |
| `use_alpha`         | A2OCPPO           | Whether to use alpha decay for PPO updates |
| `epsilon_start` / `epsilon_min` | All      | Epsilon schedule for epsilon-greedy option selection |
| `frames_decay`      | All               | Number of frames for epsilon linear decay |
| `use_epsilon_decay` | All               | Whether to use epsilon decay schedule |

Config file example:

```json
{
    "env_name": "ALE/Amidar-v5",
    "agent_name": "A2OC",
    "atari_mode": true,
    "is_atari_fire_reset_env": true,
    "seed": 123,
    "n_envs": 16,
    "n_steps_per_update": 128,
    "gamma": 0.99,
    "lam": 0.95,
    "ent_coef": 0.01,
    "actor_lr": 0.0007,
    "critic_lr": 0.0007,
    "termination_lr": 0.0007,
    "n_options": 8,
    "max_episode_steps": 600,
    "frame_skip": 4,
    "stack_size": 4,
    "render_mode": null,
    "load_model": null,
    "is_advantage_based": true,
    "eta_min": 0.01,
    "eta_max": 0.1,
    "n_runs": 1,
    "termination_regularizer": 0.01,
    "target_frames": 50000000,
    "target_episodes": 1000,
    "ppo_epochs": 10,
    "clip_epsilon": 0.1,
    "minibatch_size": 64,
    "value_clip": 1,
    "use_alpha": false,
    "epsilon_start": 0.5,
    "epsilon_min": 0.1,
    "frames_decay": 40000000,
    "use_epislon_decay": false
}
```

## How to Train

1. Modify the `config.json` file to set your environment, algorithm, and hyperparameters.
2. Run the training script:

```shell
python main.py --config config.json
```

The training loop supports both **Atari** (frame-based) and **classic Gymnasium** environments with multiple parallel environments.  
It automatically handles **ETA calculation**, logging of **rewards, losses, option lengths**, and saves trained models in the `models/` directory.

## Notes

- Agents are fully compatible with **vectorized environments** (`SyncVectorEnv`) for efficient parallel training.  
- The ETA calculation is adaptive for **Atari (frames)** and **Gymnasium classic (episodes)**, considering per-environment progress to ensure accurate estimation.  
- Both **A2OC** and **A2OCPPO** support **advantage-based termination updates**, configurable via `is_advantage_based`.  
- When `is_advantage_based` is true, `eta_max` can be a list; each value runs `n_runs` times.  
- Logging includes **CSV files for episodes and losses** for post-training analysis.
