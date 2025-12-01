import hydra
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.flywheel.manager import FlywheelManager

@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg):
    print(f"Starting DexFlyWheel for task: {cfg.task_name}")

    manager = FlywheelManager(cfg)

    # 1. Warm-up Stage
    manager.run_warmup()

    # 2. Flywheel Iterations
    for i in range(1, cfg.num_iterations + 1):
        manager.run_flywheel_iteration(i)

if __name__ == "__main__":
    main()
