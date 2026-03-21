import torch
import torch.nn as nn
from torch.distributions import Normal


class DisturberNetwork(nn.Module):
    """Learned adversarial disturber that generates state-conditioned external forces.

    Maps privileged observations to a 3D force vector applied to the robot trunk.
    Trained to maximize cost (performance degradation) subject to H-inf constraint.
    """

    def __init__(self, num_obs, hidden_dims=[128, 64], activation='elu',
                 max_force=100.0, init_noise_std=0.5):
        super().__init__()
        self.max_force = max_force

        activation_fn = _get_activation(activation)

        layers = []
        input_dim = num_obs
        for dim in hidden_dims:
            layers.append(nn.Linear(input_dim, dim))
            layers.append(activation_fn)
            input_dim = dim
        layers.append(nn.Linear(input_dim, 3))
        self.net = nn.Sequential(*layers)

        self.std = nn.Parameter(init_noise_std * torch.ones(3))
        self.distribution = None
        Normal.set_default_validate_args = False

    def forward(self, obs):
        mean = self.net(obs)
        self.distribution = Normal(mean, mean * 0. + self.std)
        return self.distribution.sample()

    def get_force_mean(self, obs):
        return self.net(obs)

    def get_log_prob(self, forces):
        return self.distribution.log_prob(forces).sum(dim=-1)

    def clamp_forces(self, forces):
        """Clamp force magnitude to max_force while preserving direction."""
        norms = forces.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(norms / self.max_force, min=1.0)
        return forces / scale

    def act(self, obs):
        forces = self.forward(obs)
        forces = self.clamp_forces(forces)
        return forces

    def act_inference(self, obs):
        mean = self.get_force_mean(obs)
        return self.clamp_forces(mean)


def _get_activation(name):
    activations = {
        'elu': nn.ELU(),
        'relu': nn.ReLU(),
        'selu': nn.SELU(),
        'tanh': nn.Tanh(),
        'lrelu': nn.LeakyReLU(),
        'silu': nn.SiLU(),
    }
    return activations.get(name, nn.ELU())
