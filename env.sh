# RoboStriker MuJoCo environment.
# Usage:  source env.sh
# Works in bash and zsh.

# Activate the uv-managed virtualenv.
source /ml/Unitree-Go2/.venv/bin/activate

# --- JAX GPU memory (RTX 4060 Laptop, 8 GB shared with the display) ---
# On-demand allocation (no big upfront grab) is the robust default on a GPU
# shared with the desktop — avoids CUDA_ERROR_OUT_OF_MEMORY at startup.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# For steadier throughput you can instead preallocate a capped fraction:
# unset XLA_PYTHON_CLIENT_PREALLOCATE; export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

# --- MuJoCo headless GPU rendering (eval videos without an X server) ---
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

echo "RoboStriker env active -> $(command -v python)"
