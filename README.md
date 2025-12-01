# DexFlyWheel for Isaac Sim

[cite_start]Implementation of "DexFlyWheel: A Scalable and Self-improving Data Generation Framework" [cite: 2] using NVIDIA Isaac Sim.

## Structure
- `src/envs`: Isaac Sim environment wrapper.
- `src/algos`: Diffusion Policy (Base) and SAC (Residual).
- `src/flywheel`: Main logic for the self-improving loop.

## Usage
1. Ensure Isaac Sim is installed.
2. Run with Isaac Sim's python:
   ```bash
   ./python.sh scripts/run_flywheel.py
   ```
