"""A GPU-enabled LanceDB Function that keeps the GPU busy and proves it ran there.

`gpu_check` reads a 384-dim `vector` column. For each batch of rows (up to 1,024) it does
two kinds of GPU work, both with PyTorch on `cuda:0`:

1. **Deep network (the heavy part).** The batch is projected to 4,096 dimensions, then sent
   through `layers` fully connected 4096 x 4096 layers with tanh, in fp16 so it runs on the
   tensor cores. With the default 512 layers that is about 17.6 TFLOP per full batch, i.e.
   roughly 0.5 to 2 seconds of sustained matrix work per batch on an NVIDIA T4.
2. **Nearest-code search (the checkable part).** Each vector is compared, by cosine
   similarity, with a fixed codebook of 65,536 random vectors (one 1024 x 384 x 65,536
   matrix product), and the index of the closest code is returned. The client rebuilds the
   same codebook from its seed and checks the answer with NumPy.

Each row gets a struct:

    {"device": "Tesla T4", "l2_norm": 19.7, "nearest_code": 40213,
     "deep_checksum": 0.0123, "gpu_ms": 812.4, "tflops": 21.7}

- `device`: the CUDA device that computed the row ("cpu" only in local runs).
- `l2_norm` and `nearest_code`: checked against NumPy by run_gpu_check.py.
- `deep_checksum`: mean of the deep network's output for the row, so its work can't be
  skipped; it is fp16 math, so it is reported, not checked exactly.
- `gpu_ms` and `tflops`: GPU time for the row's whole batch, measured with CUDA events,
  and the throughput it reached. Every row of a batch carries the same two values.

`layers` is an initialization field: bind the column with `version(vector=col("vector"),
layers=2048)` to make each batch twice as heavy, without registering a new version.

By default the Function refuses to run without CUDA (`require_gpu=True`): a job scheduled
on a CPU node fails loudly instead of quietly computing on the CPU. Pass
`require_gpu=False` (and a small `layers`) to run it locally on a laptop.

@function reads this file's source to package it, so the Function must stay in a .py file.
"""
import pyarrow as pa

from lancedb import function

DIM = 384                   # input vector size
HIDDEN = 4096               # width of the deep network
WEIGHT_SETS = 8             # distinct hidden-layer weights, reused in turn (8 x 32 MiB fp16)
CODEBOOK_SIZE = 65536       # codes in the nearest-code search
CODEBOOK_SEED = 1234        # the client rebuilds the codebook from this seed
MODEL_SEED = 5678

OUTPUT_TYPE = pa.struct([
    pa.field("device", pa.string()),
    pa.field("l2_norm", pa.float32()),
    pa.field("nearest_code", pa.int32()),
    pa.field("deep_checksum", pa.float32()),
    pa.field("gpu_ms", pa.float32()),
    pa.field("tflops", pa.float32()),
])


@function(
    pip=["torch==2.6.0", "numpy>=1.26"],
    gpu=True,                       # schedule workers on a GPU pool
    gpu_count=1,                    # GPUs per worker
    #gpu_class="Tesla T4",             # pin an operator-defined GPU pool; omitted = any GPU
    batch_size=1024,                # rows per call: one GPU transfer per batch
    row_timeout_seconds=900,        # per-batch deadline; some GPU builds require one
    input_schema=pa.schema([pa.field("vector", pa.list_(pa.float32(), DIM))]),
    output_schema=OUTPUT_TYPE,
)
class gpu_check:
    def __init__(self, require_gpu: bool = True, layers: int = 512):
        import numpy as np
        import torch

        if layers < 1:
            raise ValueError(f"layers must be at least 1, got {layers}")
        self.layers = layers

        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            self.device_name = torch.cuda.get_device_name(0)
            self.dtype = torch.float16          # tensor cores
            # Warm-up: a real matmul on the GPU, checked against its known result.
            a = torch.ones((4096, 4096), device=self.device)
            total = (a @ a).sum().item()        # every cell is 4096
            if total != 4096.0 ** 3:
                raise RuntimeError(f"GPU warm-up matmul returned {total}, expected {4096.0 ** 3}")
        elif require_gpu:
            raise RuntimeError(
                "gpu_check: CUDA is not available on this worker "
                f"(torch {torch.__version__}, built for CUDA {torch.version.cuda})"
            )
        else:
            self.device = torch.device("cpu")
            self.device_name = "cpu"
            self.dtype = torch.float32          # CPUs are slow at fp16 matmul

        # Codebook for the nearest-code search: unit vectors, built with NumPy so the
        # client can rebuild exactly the same one (see run_gpu_check.py).
        codes = np.random.default_rng(CODEBOOK_SEED).standard_normal(
            (CODEBOOK_SIZE, DIM), dtype=np.float32)
        codes /= np.linalg.norm(codes, axis=1, keepdims=True)
        self.codebook = torch.from_numpy(codes).to(self.device)            # fp32

        # Deep network weights, scaled so activations stay in tanh's useful range.
        g = torch.Generator().manual_seed(MODEL_SEED)
        self.w_in = (torch.randn(DIM, HIDDEN, generator=g) / DIM ** 0.5).to(
            self.device, self.dtype)
        self.w_hidden = [
            (torch.randn(HIDDEN, HIDDEN, generator=g) / HIDDEN ** 0.5).to(self.device, self.dtype)
            for _ in range(WEIGHT_SETS)
        ]

    def __call__(self, vector: pa.Array) -> pa.Array:
        import time

        import numpy as np
        import torch

        n = len(vector)
        # A FixedSizeListArray stores its values contiguously: take this slice's part.
        flat = vector.values.slice(vector.offset * DIM, n * DIM)
        host = np.nan_to_num(flat.to_numpy(zero_copy_only=False).reshape(n, DIM))
        null_mask = vector.is_null().to_numpy(zero_copy_only=False)

        on_cuda = self.device.type == "cuda"
        if on_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        t0 = time.perf_counter()

        with torch.inference_mode():
            x = torch.from_numpy(host).to(self.device)                     # fp32 (n, 384)
            norms = torch.linalg.vector_norm(x, dim=1)

            # 1. Nearest code by cosine similarity: (n, 384) @ (384, 65536).
            unit = x / norms.clamp_min(1e-12).unsqueeze(1)
            nearest = (unit @ self.codebook.T).argmax(dim=1)

            # 2. Deep network: 384 -> 4096, then `layers` x (4096 -> 4096, tanh), in fp16.
            h = torch.tanh(x.to(self.dtype) @ self.w_in)
            for i in range(self.layers):
                h = torch.tanh(h @ self.w_hidden[i % WEIGHT_SETS])
            checksum = h.float().mean(dim=1)

            results = torch.stack([norms, nearest.float(), checksum]).cpu().numpy()

        if on_cuda:
            end.record()
            torch.cuda.synchronize()
            gpu_ms = start.elapsed_time(end)
        else:
            gpu_ms = (time.perf_counter() - t0) * 1000.0

        flop = 2.0 * n * (DIM * CODEBOOK_SIZE + DIM * HIDDEN + self.layers * HIDDEN * HIDDEN)
        tflops = flop / (gpu_ms / 1000.0) / 1e12 if gpu_ms > 0 else 0.0

        return pa.StructArray.from_arrays(
            [
                pa.array([self.device_name] * n, type=pa.string()),
                pa.array(results[0], type=pa.float32(), mask=null_mask),
                pa.array(results[1].astype(np.int32), type=pa.int32(), mask=null_mask),
                pa.array(results[2], type=pa.float32(), mask=null_mask),
                pa.array(np.full(n, gpu_ms, dtype=np.float32), type=pa.float32()),
                pa.array(np.full(n, tflops, dtype=np.float32), type=pa.float32()),
            ],
            fields=list(OUTPUT_TYPE),
        )
