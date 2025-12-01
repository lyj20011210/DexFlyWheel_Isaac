import torch
import torch.nn as nn

class ResidualSAC(nn.Module):
    '''
    [cite_start]Residual Policy (pi_res) [cite: 140]
    Uses SAC to learn fine-grained corrections.
    Inputs: Object State + Proprioception (No Vision)
    '''
    def __init__(self, cfg):
        super().__init__()
        input_dim = cfg.env.proprio_dim + cfg.env.obj_state_dim
        action_dim = cfg.algos.base_policy.action_dim

        self.actor = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def get_action(self, obs, deterministic=False):
        # Extract state vector
        state = torch.cat([obs['proprio'], obs['object_state']], dim=-1)
        residual_action = self.actor(state)
        return residual_action
