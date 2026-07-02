"""Confirm JAX + MuJoCo see the RTX 4060 GPU.

Run:  python scripts/check_gpu.py
"""
import jax
import mujoco


def main() -> int:
    print("jax     :", jax.__version__)
    print("mujoco  :", mujoco.__version__)
    print("backend :", jax.default_backend())
    print("devices :", jax.devices())

    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if gpus:
        print(f"\n✅ GPU visible to JAX: {gpus}")
        return 0
    print("\n❌ No GPU detected by JAX — it will run on CPU (slow).")
    print("   Check: nvidia-smi, and that jax[cuda12] is installed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
