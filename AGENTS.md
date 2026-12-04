# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crate

`manifolds-rs` (lib name `manifolds_rs`, Rust 2021). Dimensionality-reduction algorithms: UMAP, densMAP, tSNE (Barnes-Hut + optional FFT), den-SNE, DREAMS, PHATE, PaCMAP, LocalMAP, Diffusion Maps, ForceAtlas2 (Barnes-Hut), NCVis, and optional parametric UMAP via `burn`. Powers the `manifoldsR` R package and the Python package in `python/`.

## Common commands

```sh
# Default build (CPU, no optional features)
cargo build --release

# Full-featured build
cargo build --release --features gpu,parametric,fft_tsne,ndarray

# CI's exact test invocations
cargo test --release --no-default-features                       # CPU only, all 3 OSes
cargo test --release --features gpu,parametric,fft_tsne,ndarray  # Full features, Linux/macOS

# Run a single test (test profile is opt-level=2, so tests take a while unbuilt)
cargo test --release --features <needed> <test_name>
cargo test --release --features gpu umap_gpu_integration_01_knn_correctness

# Large-scale diagnostics (dev-only feature, prints scaling metrics).
# Do not run these routinely: the CI invocations above are enough to validate a
# change. Run them only when asked, or when a change targets large-scale behaviour.
cargo test --release --features large_scale_diagnostics --test tsne_large_scale_diag
cargo test --release --features large_scale_diagnostics --test spectral_bench -- --nocapture
cargo bench --features large_scale_diagnostics --bench knn   # NN-Descent vs IVF, KNN_BENCH_* env vars, see the file
cargo test --release --features gpu,large_scale_diagnostics --test umap_gpu_bench -- --nocapture

# Lint / format
cargo clippy --release --all-targets --features gpu,parametric,fft_tsne,ndarray
cargo fmt

# Docs (warns on missing docs, `#![warn(missing_docs)]` in lib.rs)
cargo doc --no-deps --features gpu,parametric,fft_tsne,ndarray
```

Linux GPU tests need Vulkan (`libvulkan1 mesa-vulkan-drivers libgl1-mesa-dri`) and `WGPU_BACKEND=vulkan`.

## Feature flags

- `parametric`: parametric UMAP via `burn` (+ `serde`, `bincode` for model I/O).
- `fft_tsne`: FFT-accelerated tSNE via `rustfft` + `realfft` (pure Rust). `n_fft` is padded to the next `2^a` or `3 * 2^a` (`fft_len` in `utils/fft.rs`).
- `gpu`: GPU kNN + GPU Adam UMAP (`adam_gpu`, and the umap-learn 0.6 `adam_v06_gpu`) + device-resident three-kernel FFT tSNE + PHATE's spectral landmark selection via `cubecl` (wgpu/CUDA) and `ann-search-rs/gpu`. GPU code paths run in `f32` only (WGSL has no `f64`). `GpuTensor`, `GpuLimits`, `grid_2d`, `checked_cube_count`, `resolve_workgroup_size` and `CubeclFloat` come from `cubecl-utils-rs`; allocations and grid sizing are fallible and every limit is queried off the device, never assumed.
- `mlx`: experimental, Apple Silicon only, `f32` only. kNN, UMAP Adam (`adam_mlx`, and the umap-learn 0.6 `adam_v06_mlx`), three-kernel FFT tSNE and PHATE's spectral landmark selection on MLX via mlx-c. `build.rs` sets `cfg(mlx_available)` only if it finds mlx-c, so MLX code gates on that cfg rather than on the feature, and `MLX_AVAILABLE` reports the result.
- `ndarray`: accept `ndarray` 2-D arrays wherever a faer matrix is accepted.
- `large_scale_diagnostics`: dev-only, gates `tests/tsne_large_scale_diag.rs`, all of `tests/umap_gpu_bench.rs` (which also needs `gpu`), the `tests/*_optimiser_compare_bench.rs` files (which also need `gpu` and MLX), the timing benchmarks in `tests/spectral_bench.rs` and everything in `benches/`. Put heavy tests here so CI never compiles them. Not part of routine test runs.

Feature-gated code, tests, and prelude re-exports are conditional on these; when adding a new symbol, mirror the `#[cfg(feature = "…")]` gating in `src/prelude.rs`.

## Architecture

`src/lib.rs` is the ~6k-line facade. Every user-facing algorithm has three things there: a `<Algo>Params<T>` struct (with `Default` and `new_default_2d`), an optional `construct_<algo>_graph` helper, and the entry-point free function (`umap`, `densmap`, `tsne`, `densne`, `dreams`, `phate`, `pacmap`, `localmap`, `diffusion_maps`, `forceatlas2`, `forceatlas2_from_graph`, `ncvis`, `parametric_umap`, `train_parametric_umap_model`, `umap_gpu`, `densmap_gpu`, `tsne_gpu`, `dreams_gpu`, `phate_gpu`). Sub-modules hold the implementation:

- `src/data/`: graph construction and neighbour indices.
  - `nearest_neighbours.rs` / `nearest_neighbours_gpu.rs`: thin wrapper over `ann-search-rs`. Backends are picked by **string keys**: CPU = `"exhaustive"`, `"kmknn"`, `"balltree"`, `"annoy"`, `"nndescent"`, `"hnsw"`, `"ivf"`, `"pipnn"`; GPU = `"exhaustive_gpu"`, `"ivf_gpu"`, `"nndescent_gpu"`, `"pipnn_gpu"`; MLX (Apple Silicon, `cfg(mlx_available)`) = `"exhaustive_mlx"`, `"ivf_mlx"`, `"nndescent_mlx"`, `"pipnn_mlx"`. The Python wheel adds `"rinnd"` behind its `rinnd` feature. `ann-search-rs` is 0.14.0. The IVF and KmKNN centroids train with e-means unless `k_means = "lloyd"` (`parse_k_means`). PHATE's and diffusion maps' spectral landmarks have their own `k_means` key on `PhateDiffusionParams` / `DiffusionMapsParams`, also e-means by default.
  - `graph.rs`: fuzzy simplicial set / UMAP graph construction.
  - `init.rs`: spectral (Lanczos), random, PCA embedding initialisation.
  - `recursive_init.rs`: the umap-learn 0.6 recursive initialisation (`initialisation = "recursive"`, UMAP and densMAP).
  - `pacmap_pairs.rs`: near / mid-near / further pair sampling for PaCMAP and LocalMAP, and `PairCsr`, the per-node pair layout of the fused Adam kernels.
  - `structures.rs`: `CoordinateList<T>` (COO) and other sparse structures.
  - `synthetic.rs`: swiss roll, clusters, branching trajectories used by tests and README examples.
- `src/training/`: optimisers. `umap_optimisers.rs` (SGD and its lock-free parallel variant sharing one body, Adam, fused per-node parallel Adam, 2D specialisations), `umap_csr.rs` (the `u32` CSR graph they run on), `umap_optimiser_v06.rs` (umap-learn 0.6 Adam, `"adam_v06"`), `umap_optimiser_gpu.rs` (GPU Adam), `umap_optimiser_v06_gpu.rs` (`"adam_v06_gpu"`), `tsne_optimiser.rs`, `tsne_optimiser_gpu.rs` (device-resident three-kernel FFT), `pacmap_optimiser.rs` (PaCMAP and LocalMAP, fused per-node parallel Adam with a 2D kernel), `fa2_optimiser.rs` (ForceAtlas2, mass-weighted BH repulsion), `ncvis_optimiser.rs` (NCVis, Hogwild NCE SGD on the unweighted symmetrised kNN graph, reproducible only on a one-thread pool), `mds_optimiser.rs` (PHATE MDS). Shared Adam constants (`UMAP_BETA1`, `BETA1`, `EPS`, …) live in `training/mod.rs`.
- `src/utils/`: `bh_tree.rs` (Barnes-Hut quadtree), `fft.rs` (FFT-accelerated tSNE, `fft_tsne` only), `fft2d_gpu.rs` (2D FFT on the device), `density.rs` (densMAP, den-SNE), `dreams.rs` (DREAMS regulariser), `input.rs` (`ManifoldsMatrix`), `diffusions.rs` (PHATE + diffusion maps operators, VNE knee), `potentials.rs` (PHATE potential distance), `sparse_ops.rs`, `math.rs` (Lanczos eigenpairs, VNE), `traits.rs` (`ManifoldsFloat`, `ManifoldsFloatGpu`, `AtomicFloat`), `prefetch.rs` (`prefetch_read`, aarch64 `prfm`, no-op elsewhere), `macros.rs`.
- `src/utils/sparse_svd_gpu.rs` (feature `gpu`) and `src/mlx/sparse_svd_mlx.rs` (MLX): randomised SVD of a symmetric sparse matrix, right singular vectors only. They draw the CPU's sketch (`sketch_row_major_f32`) so a seed gives the same subspace on every backend. `SpectralBackend` in `diffusions.rs` picks where PHATE's spectral landmark SVD and k-means run; `phate_gpu` selects wgpu, `landmark_method = "spectral_mlx"` selects MLX. MLX stays a string key rather than an entry point, because the Python crate cannot see `cfg(mlx_available)`.
- `src/mlx/` (`cfg(mlx_available)`): `ffi.rs` (mlx-c bindings, Metal kernels), `umap_optimiser_mlx.rs`, `umap_optimiser_v06_mlx.rs`, `tsne_optimiser_mlx.rs`, `sparse_svd_mlx.rs`.
- `src/parametric/` (feature `parametric`): `model.rs` (encoder + `TrainedUmapModel` with serde/bincode I/O), `dataset.rs`, `batch.rs`, `parametric_train.rs`.
- `src/errors.rs`: `ManifoldsError` (thiserror). Prefer returning errors over panics; recent versions have been migrating panics to variants here.
- `src/prelude.rs`: re-exports, including `Verbosity` and `parse_verbosity_level(0|1|2)` from `ann-search-rs`.

Numeric generics: everything flows through `T: ManifoldsFloat` (CPU) or `T: ManifoldsFloatGpu` (GPU-side). GPU functions take a `cubecl::Device`, which picks the runtime at run time. Linear algebra is `faer`; parallelism is `rayon`. When a fix requires wider precision, the existing convention (see tSNE) is to cast to `f64` at the numerically sensitive step, not to widen the whole pipeline. PCA initialisation and both randomised SVDs always run in `f64`, because the `f32` factorisations break at large sample counts. The reverse holds for the CPU kNN search: `run_ann_search` always runs in `f32` and casts the distances up to `T`, bar `"exhaustive"`, which stays in `T`.

Pre-computed kNN is a first-class shortcut: every entry point bar `forceatlas2_from_graph` and `train_parametric_umap_model` accepts `Option<(Vec<Vec<usize>>, Vec<Vec<T>>)>` so callers running many embeddings can compute the graph once via `run_ann_search`. UMAP, densMAP, ForceAtlas2 and NCVis cut a wider graph to `k` (`truncate_knn`) and warn on stderr.

## Tests

Integration tests live in `tests/*.rs`, unit tests in `#[cfg(test)]` modules inside `src/`. Shared helpers in `tests/commons/mod.rs`: `create_diagnostic_data` (clustered f64) and `mat_to_f32` (for GPU tests). GPU/parametric/fft_tsne tests are guarded with `#![cfg(feature = "…")]` at file top, so they compile away when the feature is off.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3.

- `python/src/`: the PyO3 crate `manifolds-py`, lib `_manifolds`.
- `python/manifolds_rs/`: the Python package (estimators, parameter payloads, input validation, AnnData glue, datasets, `_manifolds.pyi` stubs).
- `python/tests/`: pytest suite. `python/docs/` is the mkdocs site, `python/docs/vignettes/` holds jupytext `.py` sources with generated `.ipynb` twins, built by `python/dev/vignettes.py` (`execute` or `check`).
- Versioned independently of the core crate, on purpose. See the comment at the top of `python/Cargo.toml`. The wheel reports the vendored core version as `__core_version__`. Changelog in `python/CHANGELOG.md`.
- Default features are `gpu` and `rinnd`. `mlx` is optional and needs a source build (`brew install mlx-c`), so no published wheel carries it.
- Python 3.10 or newer. Runtime dependencies are numpy and beartype; `anndata` is an optional extra.

```sh
cd python
uv sync                                    # environment, dev group included
uv run maturin develop --release           # build the extension into the venv
uv run maturin develop --release --features mlx   # Apple Silicon, MLX
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv sync --group vignettes && uv run --no-sync python dev/vignettes.py check
```

`ty` is a dev dependency but has no `[tool.ty]` table in `pyproject.toml`; it runs on defaults.

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or the upstream crates `ann-search-rs` and `cubecl-utils-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the upstream crates `ann-search-rs` and `cubecl-utils-rs` in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (`manifoldsR`, the Python package). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
