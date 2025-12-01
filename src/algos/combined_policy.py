import torch

class CombinedPolicy:
    '''
    [cite_start]pi_combined = pi_base + alpha * pi_res [cite: 143]
    '''
    def __init__(self, base_policy, res_policy, cfg):
        self.base = base_policy
        self.res = res_policy
        self.alpha = cfg.algos.residual_policy.res_scale

    def get_action(self, obs):
        # 1. Get Base Action (Human-like prior)
        base_action = self.base(obs)

        # 2. Get Residual Action (Correction)
        res_action = self.res.get_action(obs)

        # 3. Combine
        # Note: Align dimensions carefully (base might be sequence, res might be single step)
        # For simplicity here, assuming shapes match or broadcasting works
        combined_action = base_action + self.alpha * res_action
        return combined_action
