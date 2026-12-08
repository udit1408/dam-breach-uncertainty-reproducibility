# `damastra` Shallow-Water Solver

GPU-accelerated 2D subgrid finite-volume shallow-water solver with dynamic embankment breach coupling (`damastra.breach`) and unified NumPy (CPU), Apple Silicon MLX (`mlx==0.32.5`), and NVIDIA CUDA (`cupy-cuda13x`) backends, forked from FloodAstra+ R1.9 (see `PROVENANCE.md`).

- `src/damastra/`: Finite-volume engine, subgrid storage tables, Metal/CUDA/NumPy array backends, and dynamic piping/overtopping breach relations.
- `tests/unit/` and `tests/analytic/`: Standalone CPU-verifiable unit tests and analytical PDE benchmarks (`pytest`).

Install from the repository root:

```bash
pip install -r requirements.txt
pip install --no-deps ./solver
```

See the root [README.md](../README.md) and [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) for verification instructions and `AGPL-3.0-only` / commercial licensing details.
