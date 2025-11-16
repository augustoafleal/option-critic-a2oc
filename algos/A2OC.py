import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from algos.A2OCBaseAgent import A2OCBaseAgent


class A2OC(A2OCBaseAgent):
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
        atari_mode: bool = True,
        is_advantage_based: bool = False,
        eta_min: float = 0.01,
        eta_max: float = 0.1,
        termination_regularizer: float = 0,
    ):
        super().__init__(n_features, n_actions, device)
        self.to(device)
        self.n_envs = n_envs
        self.n_options = n_options
        self.atari_mode = atari_mode
        self.is_advantage_based = is_advantage_based
        self.eta_min = eta_min
        self.eta_max = eta_max
        self.termination_regularizer = termination_regularizer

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
                    {"params": trunk_params, "lr": actor_lr},
                    {"params": self.actor.parameters(), "lr": actor_lr},
                    {"params": self.critic.parameters(), "lr": critic_lr},
                    {"params": self.termination.parameters(), "lr": termination_lr},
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
                    {"params": trunk_params, "lr": actor_lr},
                    {"params": self.actor.parameters(), "lr": actor_lr},
                    {"params": self.critic.parameters(), "lr": critic_lr},
                    {"params": self.termination.parameters(), "lr": termination_lr},
                ],
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0,
            )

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
        x = self.forward(x)
        state_values = self.critic(x)

        termination_logits = self.termination(x)
        termination_probs = torch.sigmoid(termination_logits)
        termination_bernoulli = torch.distributions.Bernoulli(probs=termination_probs)
        termination_sample = termination_bernoulli.sample()

        termination = termination_sample[range(self.n_envs), current_options.long()].bool()

        random_new_options = torch.randint(0, self.n_options, (self.n_envs,), device=self.device)
        greedy_new_options = state_values.argmax(dim=1)
        new_options = torch.where(
            torch.rand(self.n_envs, device=self.device) < epsilon,
            random_new_options,
            greedy_new_options,
        )

        selected_options = torch.where(termination, new_options, current_options)

        actions_all = self.actor(x).view(-1, self.n_options, self.n_actions)
        action_probs = F.softmax(actions_all[range(self.n_envs), selected_options.long()], dim=-1)

        dist = torch.distributions.Categorical(action_probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return actions, log_probs, state_values, entropy, selected_options, termination_probs

    def get_losses(
        self,
        rewards: torch.Tensor,
        action_log_probs: torch.Tensor,
        value_preds: torch.Tensor,
        entropy: torch.Tensor,
        masks: torch.Tensor,
        gamma: float,
        lam: float,
        ent_coef: float,
        device: torch.device,
        ep_termination_probs_selected: torch.Tensor,
        current_options: torch.Tensor,
        ep_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        T = len(rewards)
        advantages = torch.zeros(T, self.n_envs, device=device)
        termination_loss = 0

        gae = torch.zeros(self.n_envs, device=device)

        for t in reversed(range(T - 1)):
            # Regular GAE calculation
            next_q_values = value_preds[t + 1].gather(1, current_options[t + 1].unsqueeze(1).long()).squeeze(1)
            current_q_values = value_preds[t].gather(1, current_options[t].unsqueeze(1).long()).squeeze(1)

            td_error = rewards[t] + gamma * masks[t] * next_q_values - current_q_values
            gae = td_error + gamma * lam * masks[t] * gae
            advantages[t] = gae

            # ================= Termination Loss ================= #
            next_q = value_preds[t + 1]  # Q(s_{t+1}, .)
            current_option = current_options[t].long()

            q_next_option = next_q.gather(1, current_option.unsqueeze(1)).squeeze(1)  # Q(s_{t+1}, o_t)
            max_next_q = next_q.max(dim=1)[0]

            # Advantage-based deliberation cost
            if self.is_advantage_based:
                eta_min, eta_max = 0.01, 0.1
                rho = 1.0
                v_s = value_preds[t].max(dim=1)[0].detach()
                q_so = current_q_values.detach()
                delta = torch.clamp(v_s - q_so, min=0.0)
                m = delta / (delta + rho)
                eta_t = eta_min + (eta_max - eta_min) * (1 - m)

                # logger(f"{delta[0]};{eta_t[0]}", "advantage_based_log.csv")

                # Termination advantage with eta_t
                termination_advantage = (q_next_option - max_next_q) + eta_t
            else:
                termination_advantage = q_next_option - max_next_q + self.termination_regularizer

            termination_probs = ep_termination_probs_selected[t + 1]
            termination_loss_t = termination_probs * termination_advantage * masks[t]
            termination_loss = termination_loss + termination_loss_t.mean()

        valid_steps = masks[: T - 1].sum() + 1e-8
        termination_loss = termination_loss / valid_steps

        # Critic + Actor loss
        critic_loss = advantages.pow(2).mul(0.5).mean()
        actor_loss = -(advantages.detach() * action_log_probs).mean() - ent_coef * entropy.mean()

        return critic_loss, actor_loss, termination_loss

    """
    def get_losses(
        self,
        rewards: torch.Tensor,
        action_log_probs: torch.Tensor,
        value_preds: torch.Tensor,
        entropy: torch.Tensor,
        masks: torch.Tensor,
        gamma: float,
        lam: float,
        ent_coef: float,
        device: torch.device,
        ep_termination_probs_selected: torch.Tensor,
        current_options: torch.Tensor,
        ep_states: torch.Tensor,
    ):

        T = len(rewards)
        advantages = torch.zeros(T, self.n_envs, device=device)
        termination_loss = 0
        gae = torch.zeros(self.n_envs, device=device)

        for t in reversed(range(T - 1)):
            next_q_values = value_preds[t + 1].gather(1, current_options[t + 1].unsqueeze(1).long()).squeeze(1)
            current_q_values = value_preds[t].gather(1, current_options[t].unsqueeze(1).long()).squeeze(1)

            td_error = rewards[t] + gamma * masks[t] * next_q_values - current_q_values
            gae = td_error + gamma * lam * masks[t] * gae
            advantages[t] = gae

            next_q = value_preds[t + 1]
            current_option = current_options[t].long()
            q_next_option = next_q.gather(1, current_option.unsqueeze(1)).squeeze(1)
            max_next_q = next_q.max(dim=1)[0]

            if self.is_advantage_based:
                rho = 1.0
                v_s = value_preds[t].max(dim=1)[0].detach()
                q_so = current_q_values.detach()
                delta = torch.clamp(v_s - q_so, min=0.0)
                m = delta / (delta + rho)
                eta_t = self.eta_min + (self.eta_max - self.eta_min) * (1 - m)
                termination_advantage = (q_next_option - max_next_q) + eta_t
            else:
                termination_advantage = q_next_option - max_next_q

            termination_probs = ep_termination_probs_selected[t + 1]
            termination_loss_t = termination_probs * termination_advantage * masks[t]
            termination_loss = termination_loss + termination_loss_t.mean()

        valid_steps = masks[: T - 1].sum() + 1e-8
        termination_loss = termination_loss / valid_steps

        critic_loss = advantages.pow(2).mul(0.5).mean()
        actor_loss = -(advantages.detach() * action_log_probs).mean() - ent_coef * entropy.mean()

        return critic_loss, actor_loss, termination_loss
    """

    def update_parameters(self, critic_loss, actor_loss, termination_loss):
        self.optim.zero_grad()
        total_loss = critic_loss + actor_loss + termination_loss
        total_loss.backward()
        self.optim.step()
