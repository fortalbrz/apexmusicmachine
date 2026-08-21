# §7 RNG & Reproducibility

Get this wrong and parallel results stop being reproducible. (Legacy
`np.random.seed/rand/...` is banned via ruff `NPY002`.)

## 7.1 Independent parallel streams — order-independent spawning

```python
from numpy.random import Generator, PCG64, SeedSequence

def make_worker_rngs(master_seed: int, n_workers: int) -> "list[Generator]":
    children = SeedSequence(master_seed).spawn(n_workers)
    return [Generator(PCG64(child)) for child in children]
```

## 7.2 Counter-based per-path RNG — bitwise-identical across decompositions

```python
from numpy.random import Generator, Philox

def path_rng(master_seed: int, path_id: int) -> Generator:
    r"""Stream depends only on (master_seed, path_id) — never on scheduling."""
    return Generator(Philox(key=master_seed, counter=path_id))
```

On GPU: `cupy.random.Generator(Philox4x3210(...))`.

## 7.3 Framework determinism (PyTorch)

```python
torch.manual_seed(seed)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic cuBLAS GEMMs.
```
