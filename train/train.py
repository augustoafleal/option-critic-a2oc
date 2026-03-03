import gymnasium as gym
import torch
import time
from datetime import datetime
import numpy as np
from gymnasium.vector import SyncVectorEnv
from tqdm import tqdm
from algos.A2OCFactory import A2OCFactory
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from util.AtariUtils import FireResetEnv
from util.Logger import Logger
import ale_py
import os


def make_gym_atari_env(env_id, num_envs, is_atari_fire_reset_env, frame_skip=4, stack_size=4, render_mode=None):
    def make_single_env():
        def _init():
            env = gym.make(
                env_id,
                frameskip=1,
                render_mode=render_mode,
                obs_type="rgb",
                full_action_space=False,
                repeat_action_probability=0,
            )
            env = AtariPreprocessing(
                env,
                frame_skip=frame_skip,
                grayscale_obs=True,
                scale_obs=True,
                terminal_on_life_loss=False,
                noop_max=30,
                screen_size=84,
            )
            if is_atari_fire_reset_env:
                env = FireResetEnv(env)
            env = FrameStackObservation(env, stack_size=stack_size)
            return env

        return _init

    return SyncVectorEnv([make_single_env() for _ in range(num_envs)])


def make_classic_env(env_name, num_envs):
    def make_single_env():
        def _init():
            return gym.make(env_name)

        return _init

    return SyncVectorEnv([make_single_env() for _ in range(num_envs)])


def run(hp, device):
    if hp["atari_mode"]:
        print("[INFO] Using Atari Gym environment.")
        envs = make_gym_atari_env(
            hp["env_name"],
            hp["n_envs"],
            hp["is_atari_fire_reset_env"],
            frame_skip=hp["frame_skip"],
            stack_size=hp["stack_size"],
            render_mode=hp["render_mode"],
        )
        n_features = hp["stack_size"]
        target_frames = hp["target_frames"]
    else:
        print("[INFO] Using classic Gym environment.")
        envs = make_classic_env(hp["env_name"], hp["n_envs"])
        n_features = envs.single_observation_space.shape[0]
        target_episodes = hp["target_episodes"]

    n_actions = envs.single_action_space.n

    n_actions = envs.single_action_space.n

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name_clean = hp["env_name"].replace("/", "")
    run_suffix = hp.get("run_suffix", "")
    run_suffix = f"_{run_suffix}" if run_suffix else ""

    logger = Logger(
        f"logs/episodes_log_{env_name_clean}{run_suffix}_{timestamp}.csv",
        header=["worker", "episode", "total_steps", "total_reward", "epsilon", "option_lengths"],
    )

    loss_logger = Logger(
        f"logs/losses_log_{env_name_clean}{run_suffix}_{timestamp}.csv",
        header=["training_step", "critic_loss", "actor_loss", "termination_loss", "entropy"],
    )

    agent = A2OCFactory.create(
        agent_name=hp["agent_name"],
        n_features=n_features,
        n_actions=n_actions,
        device=device,
        critic_lr=hp["critic_lr"],
        actor_lr=hp["actor_lr"],
        termination_lr=hp["termination_lr"],
        n_envs=hp["n_envs"],
        n_options=hp["n_options"],
        atari_mode=hp["atari_mode"],
        is_advantage_based=hp["is_advantage_based"],
        eta_min=hp["eta_min"],
        eta_max=hp["eta_max"],
        termination_regularizer=hp["termination_regularizer"],
    )

    torch.autograd.set_detect_anomaly(False)
    current_options = torch.zeros(hp["n_envs"], device=device)
    current_option_length = [0] * hp["n_envs"]
    option_lengths = {worker: {opt: [] for opt in range(hp["n_options"])} for worker in range(hp["n_envs"])}
    episode_rewards = [0] * hp["n_envs"]
    episode_counter = [0] * hp["n_envs"]
    episode_rewards_print = [0] * hp["n_envs"]

    states, _ = envs.reset()
    training_step = 0
    total_frames = 0

    print_interval = 10
    iteration_counter = 0

    if hp["atari_mode"]:
        target = hp["target_frames"]
        progress_metric = 0
    else:
        target = hp["target_episodes"]
        progress_metric = 0

    start_time = time.time()

    critic_losses, actor_losses, termination_losses, entropies = [], [], [], []

    while True:
        ep_value_preds = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], hp["n_options"], device=device)
        ep_rewards = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)
        ep_action_log_probs = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)
        masks = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)
        ep_termination_probs_selected = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)
        ep_current_options = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)
        ep_states = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], *states.shape[1:], device=device)
        ep_entropy = torch.zeros(hp["n_steps_per_update"], hp["n_envs"], device=device)

        for step in range(hp["n_steps_per_update"]):
            epsilon = 0.1

            actions, log_probs, state_value_preds, entropy, selected_options, termination_probs = agent.select_action(
                states, current_options=current_options, epsilon=epsilon
            )

            states, rewards, terminated, truncated, infos = envs.step(actions.cpu().numpy())

            rewards_raw = np.array(rewards, copy=True)
            rewards_clipped = np.sign(rewards_raw)

            ep_value_preds[step] = state_value_preds
            ep_rewards[step] = torch.tensor(rewards_clipped, device=device)
            ep_action_log_probs[step] = log_probs
            ep_termination_probs_selected[step] = (
                termination_probs.gather(1, current_options.unsqueeze(1).long()).squeeze(1).detach()
            )
            ep_entropy[step] = entropy
            masks[step] = 1 - torch.tensor(terminated, device=device, dtype=torch.float32)
            ep_current_options[step] = current_options
            ep_states[step] = torch.tensor(states, dtype=torch.float32, device=device)

            training_step += 1

            for agent_idx in range(hp["n_envs"]):
                episode_rewards[agent_idx] += rewards_raw[agent_idx]

                if selected_options[agent_idx] != current_options[agent_idx]:
                    option_idx = int(current_options[agent_idx].item())
                    option_lengths[agent_idx][option_idx].append(current_option_length[agent_idx])
                    current_option_length[agent_idx] = 0
                current_option_length[agent_idx] += 1

                if terminated[agent_idx] or truncated[agent_idx]:
                    option_idx = int(current_options[agent_idx].item())
                    option_lengths[agent_idx][option_idx].append(current_option_length[agent_idx])
                    episode_counter[agent_idx] += 1
                    episode_rewards_print[agent_idx] = episode_rewards[agent_idx]
                    logger.log(
                        agent_idx,
                        episode_counter[agent_idx],
                        training_step,
                        episode_rewards[agent_idx],
                        epsilon,
                        option_lengths[agent_idx],
                    )
                    episode_rewards[agent_idx] = 0
                    option_lengths[agent_idx] = {opt: [] for opt in range(hp["n_options"])}
                    current_option_length[agent_idx] = 0

            current_options = selected_options

        critic_loss, actor_loss, termination_loss = agent.get_losses(
            ep_rewards,
            ep_action_log_probs,
            ep_value_preds,
            ep_entropy,
            masks,
            hp["gamma"],
            hp["lam"],
            hp["ent_coef"],
            device,
            ep_termination_probs_selected,
            ep_current_options,
            ep_states,
        )

        agent.update_parameters(critic_loss, actor_loss, termination_loss)

        loss_logger.log(
            training_step,
            critic_loss.detach().cpu().item(),
            actor_loss.detach().cpu().item(),
            termination_loss.detach().cpu().item(),
            entropy.detach().mean().cpu().item(),
        )

        if hp["atari_mode"]:
            total_frames += hp["n_envs"] * hp["n_steps_per_update"]
            progress_metric = total_frames
            elapsed_time = time.time() - start_time
            frames_per_sec = total_frames / elapsed_time if elapsed_time > 0 else 0
            eta_seconds = (target - total_frames) / frames_per_sec if frames_per_sec > 0 else 0
            eta_formatted = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            done_training = total_frames >= target
        else:
            progress_metric_per_env = np.array(episode_counter)
            progress_metric = int(progress_metric_per_env.mean())
            elapsed_time = time.time() - start_time
            remaining_episodes_per_env = np.maximum(target - progress_metric_per_env, 0)
            avg_remaining_episodes = remaining_episodes_per_env.mean()
            episodes_per_sec = progress_metric / elapsed_time if elapsed_time > 0 else 0
            eta_seconds = avg_remaining_episodes / episodes_per_sec if episodes_per_sec > 0 else 0
            eta_formatted = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            done_training = np.all(progress_metric_per_env >= target)

        iteration_counter += 1

        if iteration_counter % print_interval == 0:
            last_rewards_per_agent = [round(r, 2) for r in episode_rewards_print]
            mean_rewards = np.mean(episode_rewards_print)
            print(
                f"\nTotal Steps: {training_step}, "
                f"{'Frames' if hp['atari_mode'] else 'Episodes'}: {progress_metric}, ETA: {eta_formatted}, "
                f"Last Reward per Agent: {[float(r) for r in last_rewards_per_agent]}, "
                f"Epsilon: {round(epsilon,2)}, "
                f"Mean General Rewards: {round(mean_rewards,2)}"
            )

        critic_losses.append(critic_loss.detach().cpu().numpy())
        actor_losses.append(actor_loss.detach().cpu().numpy())
        entropies.append(ep_entropy.mean().detach().cpu().numpy())

        if done_training:
            print(f"\nTraining finished: reached {'target_frames' if hp['atari_mode'] else 'target_episodes'}.")
            break

    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name_clean = hp["env_name"].replace("/", "")
    model_path = os.path.join(save_dir, f"A2OC_{env_name_clean}{run_suffix}_{timestamp}.pth")

    torch.save(agent.state_dict(), model_path)
    print(f"\n[INFO] Model saved successfully at: {model_path}")
