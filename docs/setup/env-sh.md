# env.sh

Activate the venv and set GPU / headless-render env vars.

**Usage:** `source env.sh` (bash or zsh)

## Sets
| Var | Value | Why |
| --- | --- | --- |
| (venv) | `.venv/bin/activate` | uv-managed Python 3.11 |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` | on-demand VRAM; avoids startup OOM on shared 8 GB GPU |
| `MUJOCO_GL` | `egl` | headless GPU rendering (no X server) |
| `PYOPENGL_PLATFORM` | `egl` | same, for PyOpenGL |

## Notes
- For steadier throughput instead of on-demand: unset `PREALLOCATE`, set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8` (see comment in file).
- Prints the active `python` path on success.
