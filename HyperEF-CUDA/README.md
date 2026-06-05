# HyperEF-CUDA

A multi-GPU CUDA implementation of **HyperEF**, a spectral hypergraph
coarsening (reduction) method. Given a large hypergraph, HyperEF repeatedly
merges strongly-coupled vertices into supernodes, producing a much smaller
hypergraph that preserves the key spectral (structural) properties of the
original. This is useful for accelerating downstream tasks such as
partitioning, clustering, and solving on very large hypergraphs.

This implementation reproduces the reference HyperEF algorithm on the GPU and
uses up to 4 GPUs in parallel to run the sampling + filtering stages
concurrently.

## What it does

For each coarsening level the pipeline runs:

1. **Clique sampling** — 4 sampling variants approximate each hyperedge by a
   weighted graph (each variant uses a different sample-count formula).
2. **Spectral filtering** — a smoothed-vector filter (`SmS` power-iteration
   style sweeps via cuSPARSE SpMV) produces embedding vectors `SV1..SV4`.
3. **Concatenation** — `SV = [SV1 SV2 SV3 SV4]`.
4. **QR + HSC + Eratio + Evec** — computes a per-hyperedge effective-resistance
   score from the embedding.
5. **Coarsening + local clustering** — contracts low-score hyperedges, remaps
   vertices to supernodes, and updates weights / effective node weights
   (`Neff`).

The 4 sampling+filtering legs run on separate GPUs (round-robin if fewer than
4 are available), then the rest of the pipeline runs on the master GPU (GPU 0).

## Requirements

- NVIDIA GPU with compute capability **7.0+** (built/tested on Tesla V100S).
- **CUDA Toolkit 11.x** (`nvcc`, cuSPARSE, cuBLAS, cuSOLVER).
- An OpenMP-capable host compiler (`-fopenmp`).

If your GPU is not `sm_70`, edit `ARCH` in the `Makefile` (e.g. `-arch=sm_80`
for A100, `-arch=sm_90` for H100).

## Build

```bash
make
```

This produces the `hyperef` executable. (`make run` builds and runs the
bundled sample.)

## Run

```bash
./hyperef <input.hgr> <R> <L> <num_gpus>
```

| Argument     | Meaning                                              | Example          |
|--------------|------------------------------------------------------|------------------|
| `input.hgr`  | Path to the input hypergraph                         | `data/sample.hgr`|
| `R`          | Reduction parameter, must be in `(0, 1]`             | `1.0`            |
| `L`          | Number of coarsening levels                          | `1`              |
| `num_gpus`   | Number of GPUs to use (1–4)                          | `4`              |

Examples:

```bash
# Bundled tiny sample, 1 level, 4 GPUs
./hyperef data/sample.hgr 1.0 1 4

# Single GPU
./hyperef data/sample.hgr 1.0 1 1

# Helper script (builds first)
./run.sh data/sample.hgr 1.0 1 4
```

To pick specific GPUs, use `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 ./hyperef data/sample.hgr 1.0 1 4
```

## Input data format (`.hgr`)

Plain-text hypergraph file:

- **Line 1 (header):** `<num_hyperedges> <num_vertices>`
- **Each following line:** one hyperedge, listed as space-separated vertex IDs
  (vertex IDs are **1-based**).

Example (`data/sample.hgr`):

```
106 111
42 87
1 56
99 13
...
```

A small `data/sample.hgr` is included so you can run immediately. To use your
own data, drop additional `.hgr` files into `data/` and pass the path as the
first argument:

```bash
./hyperef data/my_graph.hgr 1.0 1 4
```

> Note: large datasets are excluded from git via `.gitignore` (only
> `data/sample.hgr` is tracked). Add your own datasets locally.

## Output

- Per-phase and per-level timing is printed to stdout, ending with a
  **TIMING SUMMARY** table and a preview of the final `Evec`.
- The final-level `Evec` values are written to `results/cuda_evec.txt`.

## Project layout

```
HyperEF-CUDA/
├── hyperef.cu        # full CUDA pipeline (single translation unit)
├── Makefile          # build with `make`
├── run.sh            # convenience build-and-run script
├── data/
│   └── sample.hgr    # small example hypergraph
└── results/          # output Evec is written here
```
