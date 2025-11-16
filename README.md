## A2OC-PPO: Advantage Actor-Option-Critic with PPO

This project implements a custom reinforcement learning agent combining Options Framework with A2OC and Proximal Policy Optimization (PPO).  
The agent learns both **intra-option policies**, **termination functions**, and a **critic**, while training on Atari or classic Gym environments using vectorized environments.

## Features
- Option-based hierarchical reinforcement learning  
- PPO-style clipped updates for actor, critic, and termination networks  
- Frame-based training loop for Atari  
- Support for multi-environment parallel training  
- Linear epsilon decay and adaptive alpha scheduling  
- Logging of rewards, losses, option lengths, and training statistics  
- Automatic model saving

## Project Structure
- `algos/` — Implementation of A2OC, PPO logic, losses, option policies, termination network  
- `util/` — Environment helpers, Atari preprocessing, logging tools  
- `main.py` or training script — Runs training loop  
- `models/` — Saved neural network weights  
- `logs/` — Training and episode CSV logs

## How to Train
Modify `hp` (hyperparameters) in `config.json` file and run:
```bash
python main.py
```