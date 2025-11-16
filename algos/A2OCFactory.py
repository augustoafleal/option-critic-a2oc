from algos.A2OCBaseAgent import A2OCBaseAgent
from algos.A2OC import A2OC
from algos.A2OCPPO import A2OCPPO


class A2OCFactory:

    _registry = {
        "A2OC": A2OC,
        "A2OCPPO": A2OCPPO,
    }

    @staticmethod
    def create(
        agent_name,
        n_features,
        n_actions,
        device,
        critic_lr,
        actor_lr,
        termination_lr,
        n_envs=1,
        n_options=2,
        atari_mode=True,
        is_advantage_based=False,
        eta_min=0.01,
        eta_max=0.1,
        termination_regularizer=0,
        ppo_epochs=4,
        clip_epsilon=0.2,
        minibatch_size=256,
        value_clip=0.2,
        total_frames=1_000_000,
        use_alpha=False,
    ):
        if agent_name not in A2OCFactory._registry:
            raise ValueError(f"Agent '{agent_name}' not found. " f"Available: {list(A2OCFactory._registry.keys())}")

        AgentClass = A2OCFactory._registry[agent_name]

        if agent_name == "A2OCPPO":
            return AgentClass(
                n_features=n_features,
                n_actions=n_actions,
                device=device,
                critic_lr=critic_lr,
                actor_lr=actor_lr,
                termination_lr=termination_lr,
                n_envs=n_envs,
                n_options=n_options,
                atari_mode=atari_mode,
                is_advantage_based=is_advantage_based,
                eta_min=eta_min,
                eta_max=eta_max,
                termination_regularizer=termination_regularizer,
                ppo_epochs=ppo_epochs,
                clip_epsilon=clip_epsilon,
                minibatch_size=minibatch_size,
                value_clip=value_clip,
                use_alpha=use_alpha,
                total_frames=total_frames,
            )
        elif agent_name == "A2OC":
            return AgentClass(
                n_features=n_features,
                n_actions=n_actions,
                device=device,
                critic_lr=critic_lr,
                actor_lr=actor_lr,
                termination_lr=termination_lr,
                n_envs=n_envs,
                n_options=n_options,
                atari_mode=atari_mode,
                is_advantage_based=is_advantage_based,
                eta_min=eta_min,
                eta_max=eta_max,
                termination_regularizer=termination_regularizer,
            )

    @staticmethod
    def register(name, cls):
        if not issubclass(cls, A2OCBaseAgent):
            raise TypeError(f"{cls.__name__} is not a subclass of A2OCBaseAgent.")
        A2OCFactory._registry[name] = cls
