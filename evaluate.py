import torch
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from util.RenderRecorder import RenderRecorder
from util.AtariUtils import FireResetEnv
from algos.A2OCFactory import A2OCFactory

import csv
import os
from datetime import datetime


def save_option_history_to_csv(option_history, output_dir="logs", filename_prefix="option_trace"):

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{filename_prefix}_{timestamp}.csv"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, mode="w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["option", "duration"])
        for option, duration in option_history:
            writer.writerow([option, duration])

    return filepath


def make_render_env(env_id, atari_mode, stack_size=4, seed=0, is_atari_fire_reset_env=True):
    if atari_mode:
        env = gym.make(
            env_id,
            frameskip=1,
            render_mode="rgb_array",
            obs_type="rgb",
            full_action_space=False,
            repeat_action_probability=0,
        )
        env = AtariPreprocessing(
            env,
            frame_skip=4,
            grayscale_obs=True,
            scale_obs=True,
            terminal_on_life_loss=False,
            noop_max=30,
            screen_size=84,
        )
        if is_atari_fire_reset_env:
            env = FireResetEnv(env)
        env = FrameStackObservation(env, stack_size=stack_size)
    else:
        env = gym.make(env_id, render_mode="rgb_array")
    env.reset(seed=seed)
    return env


def run(hp, device):
    print(f"[INFO] Loading model from {hp['load_model']}...")

    test_env = make_render_env(
        hp["env_name"],
        hp["atari_mode"],
        hp.get("stack_size", 4),
        seed=hp["seed"],
        is_atari_fire_reset_env=hp["is_atari_fire_reset_env"],
    )

    if hp["atari_mode"]:
        n_features = hp["stack_size"]
    else:
        n_features = test_env.observation_space.shape[0]

    n_actions = test_env.action_space.n

    agent = A2OCFactory.create(
        agent_name="A2OC",
        n_features=n_features,
        n_actions=n_actions,
        device=device,
        critic_lr=hp["critic_lr"],
        actor_lr=hp["actor_lr"],
        termination_lr=hp["termination_lr"],
        n_envs=1,
        n_options=hp["n_options"],
        atari_mode=hp["atari_mode"],
        is_advantage_based=hp["is_advantage_based"],
        eta_min=hp["eta_min"],
        eta_max=hp["eta_max"],
        termination_regularizer=hp["termination_regularizer"],
    )

    state_dict = torch.load(hp["load_model"], map_location=device)
    agent.load_state_dict(state_dict)
    agent.eval()
    agent.device = device
    current_options = torch.zeros(1, device=device)
    run_episodes = 1

    rewards = []
    epsilon = 0.1

    for ep in range(run_episodes):
        state, _ = test_env.reset(seed=hp["seed"] + ep)
        done = False
        total_reward = 0

        current_option = torch.zeros(1, dtype=torch.long, device=device)
        option_duration = 0
        option_history = []

        while not done:
            with torch.no_grad():
                if hp["atari_mode"]:
                    state_tensor = torch.as_tensor(state, device=device).unsqueeze(0)
                else:
                    state_tensor = torch.as_tensor(np.expand_dims(state, axis=0), device=device)

                action, _, _, _, selected_options, _ = agent.select_action(
                    state_tensor, current_options=current_option, epsilon=epsilon
                )

                action = action.item()

                if torch.is_tensor(selected_options) and selected_options.ndim > 0:
                    selected_option_val = selected_options[0].item()
                else:
                    selected_option_val = selected_options.item()

                if selected_option_val != current_option.item():
                    option_history.append((current_option.item(), option_duration))
                    current_option = torch.tensor([selected_option_val], device=device)
                    option_duration = 0

                option_duration += 1

            next_state, reward, terminated, truncated, _ = test_env.step(action)
            total_reward += reward
            state = next_state
            done = terminated or truncated

        option_history.append((current_option.item(), option_duration))

        rewards.append(total_reward)

        save_option_history_to_csv(option_history, output_dir="logs", filename_prefix=f"option_trace_ep{ep+1}")

        mean_reward = np.mean(rewards)

        video_file_name = hp["env_name"].replace("/", "_")
        recorder = RenderRecorder(filename=f"video/{ep}_{video_file_name}.mp4", fps=30)
        test_env = make_render_env(
            hp["env_name"],
            hp["atari_mode"],
            hp.get("stack_size", 4),
            seed=hp["seed"],
            is_atari_fire_reset_env=hp["is_atari_fire_reset_env"],
        )
        states, _ = test_env.reset()
        done, total_reward = False, 0

        while not done:
            with torch.no_grad():
                if hp["atari_mode"]:
                    state_tensor = torch.as_tensor(state, device=device).unsqueeze(0)
                else:
                    state_tensor = torch.as_tensor(np.expand_dims(state, axis=0), device=device)

                action, _, _, _, selected_options, _ = agent.select_action(
                    state_tensor, current_options=current_option, epsilon=epsilon
                )

                action = action.item()

            next_state, reward, terminated, truncated, _ = test_env.step(action)
            total_reward += reward
            frame = test_env.render()
            recorder.capture(frame)
            state = next_state
            done = terminated or truncated

        recorder.save()
        print(f"[INFO] Video saved to {recorder.filename} | Reward: {total_reward:.2f}")
