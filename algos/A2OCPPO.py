import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from algos.A2OCBaseAgent import A2OCBaseAgent


class A2OCPPO(A2OCBaseAgent):
    def __init__(
        self,
        n_features: int,
        n_actions: int,
        device: torch.device,
        critic_lr: float,
        actor_lr: float,
        termination_lr: float,
        n_envs: int,
        n_options: int,
        total_frames: int,
        use_alpha: bool = False,
        atari_mode: bool = True,
        is_advantage_based: bool = False,
        eta_min: float = 0.01,
        eta_max: float = 0.1,
        termination_regularizer: float = 0,
        # --- PPO hyperparams ---
        ppo_epochs: int = 4,
        clip_epsilon: float = 0.2,
        minibatch_size: int = 64,
        value_clip: float = 0.2,
    ):
        super().__init__(n_features, n_actions, device)

        self.alpha = 1.0
        self.current_frame = 0
        self.total_frames = total_frames
        self.use_alpha = use_alpha

        self.n_envs = n_envs
        self.n_options = n_options
        self.atari_mode = atari_mode
        self.is_advantage_based = is_advantage_based
        self.eta_min = eta_min
        self.eta_max = eta_max
        self.termination_regularizer = termination_regularizer

        # PPO params
        self.ppo_epochs = ppo_epochs
        self.clip_epsilon = clip_epsilon
        self.minibatch_size = minibatch_size
        self.value_clip = value_clip

        if self.atari_mode:
            self.conv1 = nn.Conv2d(n_features, 32, kernel_size=8, stride=4)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
            self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

            self.flattened_size = 64 * 7 * 7
            self.fc_features = nn.Linear(self.flattened_size, 512)

            self.critic = nn.Linear(512, n_options).to(device)
            self.actor = nn.Linear(512, n_options * n_actions).to(device)
            self.termination = nn.Linear(512, n_options).to(device)

            trunk_params = (
                list(self.conv1.parameters())
                + list(self.conv2.parameters())
                + list(self.conv3.parameters())
                + list(self.fc_features.parameters())
            )

            self.optim = optim.Adam(
                [
                    {"params": trunk_params, "lr": actor_lr, "initial_lr": actor_lr},  # === ADDED initial_lr ===
                    {"params": self.actor.parameters(), "lr": actor_lr, "initial_lr": actor_lr},
                    {"params": self.critic.parameters(), "lr": critic_lr, "initial_lr": critic_lr},
                    {"params": self.termination.parameters(), "lr": termination_lr, "initial_lr": termination_lr},
                ],
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0,
            )

        if not self.atari_mode:
            hidden_units = (256, 256)
            self.hidden_layers = nn.Sequential(
                nn.Linear(n_features, hidden_units[0]),
                nn.ReLU(),
                nn.Linear(hidden_units[0], hidden_units[1]),
                nn.ReLU(),
            )
            self.critic = nn.Linear(hidden_units[1], self.n_options).to(self.device)
            self.actor = nn.Linear(hidden_units[1], self.n_options * self.n_actions).to(self.device)
            self.termination = nn.Linear(hidden_units[1], self.n_options).to(self.device)

            trunk_params = list(self.hidden_layers.parameters())
            self.optim = optim.Adam(
                [
                    {"params": trunk_params, "lr": actor_lr, "initial_lr": actor_lr},
                    {"params": self.actor.parameters(), "lr": actor_lr, "initial_lr": actor_lr},
                    {"params": self.critic.parameters(), "lr": critic_lr, "initial_lr": critic_lr},
                    {"params": self.termination.parameters(), "lr": termination_lr, "initial_lr": termination_lr},
                ],
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0,
            )

    def update_alpha(self):
        self.alpha = max(0.0, 1.0 - self.current_frame / self.total_frames)

    def forward(self, x: np.ndarray) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=self.device)

        if self.atari_mode:
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            x = torch.flatten(x, 1)

            if x.shape[1] != self.fc_features.in_features:
                raise ValueError(f"Expected input for fc_features: {self.fc_features.in_features}, got {x.shape[1]}")
            x = F.relu(self.fc_features(x))

        else:
            x = self.hidden_layers(x)

        return x

    def select_action(self, x: np.ndarray, current_options: torch.Tensor, epsilon: float):
        # Ensure current_options is a clean tensor
        current_options = current_options.to(self.device).long().view(-1)

        # Forward
        x = self.forward(x)
        state_values = self.critic(x)  # (n_envs, n_options)

        # --- Termination ---
        termination_logits = self.termination(x)
        termination_probs = torch.sigmoid(termination_logits)  # (n_envs, n_options)

        termination_dist = torch.distributions.Bernoulli(probs=termination_probs)
        termination_sample = termination_dist.sample()  # (n_envs, n_options)

        # termination for each env based on current option
        termination = termination_sample[torch.arange(self.n_envs, device=self.device), current_options].bool()

        # --- Option selection ---
        random_new_options = torch.randint(0, self.n_options, (self.n_envs,), device=self.device)

        greedy_new_options = state_values.argmax(dim=1)

        # ε-greedy between random and greedy options
        new_options = torch.where(
            torch.rand(self.n_envs, device=self.device) < epsilon,
            random_new_options,
            greedy_new_options,
        )

        # Apply termination mask
        selected_options = torch.where(termination, new_options, current_options)

        # ENSURE selected_options is int64 and correct shape
        selected_options = selected_options.long().view(-1)

        # --- Action selection ---
        # actor(x): (n_envs * n_options, n_actions)
        actions_all = self.actor(x).view(self.n_envs, self.n_options, self.n_actions)

        # Select logits for each env’s chosen option
        action_logits = actions_all[torch.arange(self.n_envs, device=self.device), selected_options]

        action_probs = F.softmax(action_logits, dim=-1)

        dist = torch.distributions.Categorical(action_probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return actions, log_probs, state_values, entropy, selected_options, termination_probs

    def compute_gae_and_returns(self, rewards, value_preds, masks, gamma, lam, device):
        T = len(rewards)
        advantages = torch.zeros(T, self.n_envs, device=device)
        gae = torch.zeros(self.n_envs, device=device)

        return advantages

    def get_losses(
        self,
        rewards: torch.Tensor,
        action_log_probs: torch.Tensor,
        old_action_log_probs: torch.Tensor,
        value_preds: torch.Tensor,
        entropy: torch.Tensor,
        masks: torch.Tensor,
        gamma: float,
        lam: float,
        ent_coef: float,
        device: torch.device,
        ep_termination_probs_selected: torch.Tensor,
        current_options: torch.Tensor,
        ep_states: torch.Tensor = None,
        clip_epsilon: float | None = None,
    ):
        if clip_epsilon is None:
            clip_epsilon = self.clip_epsilon

        T = len(rewards)

        # === Compute advantages using GAE ===
        advantages = torch.zeros(T, self.n_envs, device=device)
        gae = torch.zeros(self.n_envs, device=device)
        for t in reversed(range(T - 1)):
            next_q_values = value_preds[t + 1].gather(1, current_options[t + 1].unsqueeze(1).long()).squeeze(1)
            current_q_values = value_preds[t].gather(1, current_options[t].unsqueeze(1).long()).squeeze(1)

            td_error = rewards[t] + gamma * masks[t] * next_q_values - current_q_values
            gae = td_error + gamma * lam * masks[t] * gae
            advantages[t] = gae

        # returns = advantages + values (for chosen options)
        values_for_chosen = value_preds.gather(2, current_options.unsqueeze(2).long()).squeeze(2)  # [T, n_envs]
        returns = advantages + values_for_chosen

        # flatten time and env dims for PPO calculations
        flat_adv = advantages.view(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        flat_new_log = action_log_probs.view(-1)
        flat_old_log = old_action_log_probs.view(-1)
        flat_entropy = entropy.view(-1)
        flat_returns = returns.view(-1)
        flat_values = values_for_chosen.view(-1)
        flat_masks = masks.view(-1)

        # ratio
        ratio = torch.exp(flat_new_log - flat_old_log)
        surr1 = ratio * flat_adv
        surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * flat_adv
        actor_loss = -torch.min(surr1, surr2).mean() - ent_coef * flat_entropy.mean()

        critic_loss = (flat_returns - flat_values).pow(2).mul(0.5).mean()

        termination_loss = 0.0
        for t in reversed(range(T - 1)):

            next_q = value_preds[t + 1]  # [n_envs, n_options]
            current_option = current_options[t].long()

            q_next_option = next_q.gather(1, current_option.unsqueeze(1)).squeeze(1)
            max_next_q = next_q.max(dim=1)[0]

            if self.is_advantage_based:
                rho = 1.0
                v_s = value_preds[t].max(dim=1)[0].detach()
                q_so = value_preds[t].gather(1, current_option.unsqueeze(1)).squeeze(1).detach()
                delta = torch.clamp(v_s - q_so, min=0.0)
                m = delta / (delta + rho)
                eta_t = self.eta_min + (self.eta_max - self.eta_min) * (1 - m)
                termination_advantage = (q_next_option - max_next_q) + eta_t
            else:
                termination_advantage = q_next_option - max_next_q + self.termination_regularizer

            termination_probs = ep_termination_probs_selected[t + 1]
            termination_loss_t = termination_probs * termination_advantage * masks[t]
            termination_loss = termination_loss + termination_loss_t.mean()

        valid_steps = masks[: T - 1].sum() + 1e-8
        termination_loss = termination_loss / valid_steps

        return critic_loss, actor_loss, termination_loss

    def update_parameters(
        self,
        rewards: torch.Tensor,
        action_log_probs: torch.Tensor,
        old_action_log_probs: torch.Tensor,
        value_preds: torch.Tensor,
        entropy: torch.Tensor,
        masks: torch.Tensor,
        gamma: float,
        lam: float,
        ent_coef: float,
        ep_termination_probs_selected: torch.Tensor,
        current_options: torch.Tensor,
        device,
        ep_states: torch.Tensor = None,
        ep_actions: torch.Tensor = None,
    ):

        for pg in self.optim.param_groups:
            pg["lr"] = pg["initial_lr"] * self.alpha

        # =============================================================
        # === COMPUTE α-ANNEALED CLIP EPSILON ===
        effective_clip = self.clip_epsilon * self.alpha
        # =============================================================

        T = rewards.shape[0]
        batch_size = T * self.n_envs

        # Safety check
        if ep_states is None or ep_actions is None:
            raise ValueError("ep_states and ep_actions must be provided to update_parameters().")

        rewards_det = rewards.detach()
        masks_det = masks.detach()
        old_log_det = old_action_log_probs.detach()
        value_preds_det = value_preds.detach()
        entropy_det = entropy.detach()
        term_probs_det = ep_termination_probs_selected.detach()
        options_det = current_options.detach()

        advantages = torch.zeros(T, self.n_envs, device=self.device)
        gae = torch.zeros(self.n_envs, device=self.device)

        for t in reversed(range(T - 1)):
            next_q = value_preds_det[t + 1].gather(1, options_det[t + 1].unsqueeze(1)).squeeze(1)
            cur_q = value_preds_det[t].gather(1, options_det[t].unsqueeze(1)).squeeze(1)
            td = rewards_det[t] + gamma * masks_det[t] * next_q - cur_q
            gae = td + gamma * lam * masks_det[t] * gae
            advantages[t] = gae

        values_for_chosen = value_preds_det.gather(2, options_det.unsqueeze(2)).squeeze(2)
        returns = advantages + values_for_chosen

        # Flatten for minibatches
        flat_adv = advantages.view(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_returns = returns.view(-1)
        flat_old_log = old_log_det.view(-1)

        # ============================================
        # 2. Compute Termination Loss ONCE
        # ============================================

        termination_loss = 0.0
        for t in reversed(range(T - 1)):

            next_q = value_preds_det[t + 1]
            cur_opt = options_det[t]

            q_next = next_q.gather(1, cur_opt.unsqueeze(1)).squeeze(1)
            max_next = next_q.max(dim=1)[0]

            if self.is_advantage_based:
                v_s = value_preds_det[t].max(dim=1)[0].detach()
                q_so = value_preds_det[t].gather(1, cur_opt.unsqueeze(1)).squeeze(1).detach()
                delta = torch.clamp(v_s - q_so, min=0.0)
                m = delta / (delta + 1.0)
                eta_t = self.eta_min + (self.eta_max - self.eta_min) * (1 - m)
                term_adv = (q_next - max_next) + eta_t
            else:
                term_adv = (q_next - max_next) + self.termination_regularizer

            term_probs = term_probs_det[t + 1]
            term_loss_t = term_probs * term_adv * masks_det[t]
            termination_loss += term_loss_t.mean()

        valid_steps = masks_det[: T - 1].sum() + 1e-8
        termination_loss = termination_loss / valid_steps

        # ============================================
        # 3. PPO Minibatch Updates
        # ============================================

        for epoch in range(self.ppo_epochs):
            perm = torch.randperm(batch_size, device=self.device)

            for start in range(0, batch_size, self.minibatch_size):
                mb_idx = perm[start : start + self.minibatch_size]

                t_idx = mb_idx // self.n_envs
                e_idx = mb_idx % self.n_envs

                states_mb = ep_states[t_idx, e_idx]
                actions_mb = ep_actions[t_idx, e_idx].long()
                options_mb = options_det[t_idx, e_idx].long()

                # Forward pass
                x = self.forward(states_mb)
                logits_all = self.actor(x).view(-1, self.n_options, self.n_actions)
                logits_mb = logits_all[range(len(options_mb)), options_mb]
                probs_mb = F.softmax(logits_mb, dim=-1)
                dist = torch.distributions.Categorical(probs_mb)

                new_log = dist.log_prob(actions_mb)
                entropy_mb = dist.entropy().mean()

                values_all = self.critic(x)
                values_mb = values_all.gather(1, options_mb.unsqueeze(1)).squeeze(1)

                # PPO ratio
                mb_old_log = flat_old_log[mb_idx]
                mb_adv = flat_adv[mb_idx]
                mb_returns = flat_returns[mb_idx]

                ratio = torch.exp(new_log - mb_old_log)
                surr1 = ratio * mb_adv

                # =============================================================
                # === USE α-ANNEALED CLIPPING HERE ===
                surr2 = torch.clamp(ratio, 1 - effective_clip, 1 + effective_clip) * mb_adv
                # =============================================================

                actor_loss = -torch.min(surr1, surr2).mean() - ent_coef * entropy_mb
                critic_loss = (mb_returns - values_mb).pow(2).mul(0.5).mean()

                if epoch == 0 and start == 0:
                    total_loss = actor_loss + critic_loss + termination_loss
                else:
                    total_loss = actor_loss + critic_loss

                self.optim.zero_grad()
                total_loss.backward()
                self.optim.step()
