import torch
from abc import ABC, abstractmethod


class A2OCBaseAgent(torch.nn.Module, ABC):

    def __init__(self, n_features, n_actions, device):
        super().__init__()
        self.n_features = n_features
        self.n_actions = n_actions
        self.device = device

    @abstractmethod
    def select_action(self, *args, **kwargs):
        pass

    @abstractmethod
    def get_losses(self, *args, **kwargs):
        pass

    @abstractmethod
    def update_parameters(self, *args, **kwargs):
        pass
