# LanceDB Function with a GPU

A Function that asks for a GPU, does real work on it with PyTorch, and writes back proof that it ran there.

| File | Purpose |
|---|---|
| `gpu_functions.py` | the `gpu_check` Function: `gpu=True`, `torch` in `pip`, a GPU matmul at start-up, then the L2 norm of every `vector` computed on the GPU |
| `run_gpu_check.py` | registers the Function, creates a `gpu_check` table of random 384-dim vectors, adds and backfills the column, and verifies the result |

## What the Function does

- **Start-up (once per worker):** refuses to start if CUDA isn't available (`require_gpu=True`), then multiplies two 4096 x 4096 matrices on `cuda:0` and checks the result.
- **Start-up, continued:** builds a 65,536-code codebook from a fixed seed and the deep network's weights, and moves them to the GPU.
- **Each batch (up to 1,024 rows):** copies the vectors to the GPU in one transfer, then:
  - computes each vector's L2 norm;
  - finds its nearest code by cosine similarity (one 1024 x 384 x 65,536 matrix product);
  - sends the batch through a deep fp16 network on the tensor cores: 384 to 4,096, then `layers` (default 512) layers of 4096 x 4096 with tanh. That's about 17.6 TFLOP per full batch, the part that keeps the GPU busy.

Each row gets `{"device", "l2_norm", "nearest_code", "deep_checksum", "gpu_ms", "tflops"}`. `gpu_ms` and `tflops` are measured with CUDA events for the row's whole batch. To make the work heavier without registering a new version, bind the column with a larger `layers`, for example `version(vector=col("vector"), layers=2048)`.

GPU settings in the decorator:

| Option | Value | Meaning |
|---|---|---|
| `gpu` | `True` | run on a GPU pool (runtime `python_v2`) |
| `gpu_count` | `1` | GPUs per worker |
| `gpu_class` | not set | any GPU class; set e.g. `"a10g"` or `"h100"` to choose a pool your operator has configured |
| `row_timeout_seconds` | `900` | per-batch deadline; some Enterprise builds reject a GPU refresh without one |
| `pip` | `torch==2.6.0`, `numpy` | the PyPI Linux `torch` wheel bundles the CUDA runtime, so the worker only needs the NVIDIA driver |

## Run it

From `lancedb-functions/`, with the lab's virtual environment (lancedb 0.42.x, which has the `lancedb.function` API):

```bash
cd functions-with-gpu
python run_gpu_check.py              # LOCAL mode if LANCEDB_URI is unset: runs on CPU
```

With the cluster variables set (`LANCEDB_URI`, `LANCEDB_API_KEY`, `LANCEDB_HOST_OVERRIDE`, `LANCEDB_SQL_HOST_OVERRIDE`, optional `LAB_USER`, `LANCEDB_REGION`), the same command runs on the cluster. Expected output looks like this:

```
registered gpu_check v1 in 412s
table gpu_check: 5000 rows, columns ['id', 'vector', 'gpu_check']
refresh job <job-id>
finished in 95s | rows assigned: 5000 | rows failed: 0
rows read back: 5000 | without a value: 0 | wrong norm: 0
devices: {'Tesla T4': 5000}
GPU work: 5 batches | 6.1s in total | per batch median 1250 ms, max 1290 ms | median 14.1 TFLOPS
PASS
```

**It is working when** `devices` lists only NVIDIA devices and the last line is `PASS`. The `GPU work` numbers there are illustrative, not measured. Registration installs `torch`, so the first one takes several minutes; later ones reuse the environment.

## If it fails

| Symptom | Likely cause |
|---|---|
| job fails with `CUDA is not available on this worker` | the worker has no GPU or no driver: check the cluster's GPU pool and `gpu_class` |
| registration or refresh rejected with a GPU or `gpu_class` error | the cluster has no GPU pool, or not one of that class |
| refresh rejected for a missing deadline | set `row_timeout_seconds` on the refresh, or keep it on the decorator |
| `ValueError: @function requires inspectable Python source` | the Function was defined in a notebook cell: keep it in `gpu_functions.py` |

## How this was tested

Only locally, on 2026-12-14, with lancedb 0.42.1 and Python 3.13 on macOS (no GPU): the decorator builds a `python_v2` runtime with `gpu=True` and 1 GPU per worker, `run_gpu_check.py` passes in LOCAL mode on CPU, and `gpu_check()` without `require_gpu=False` refuses to run without CUDA. **It has not run on a cluster or on a GPU yet**: the cluster output above is the expected shape, not a recorded run.
