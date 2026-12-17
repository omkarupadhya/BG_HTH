"""B3: how does brute-force search (NumPy) scale with corpus size?

Synthetic random unit vectors (speed and memory do not depend on content).
ZERO API calls. Numbers depend on the machine; this run's CPU is noted in
the output. Usage: python evaluation/scale_bench.py -> evaluation/scale_results.md
"""
import platform
import time
from pathlib import Path

import numpy as np

CHUNKS_PER_SCHEME = 10.5          # measured: 1,371 chunks / 131 schemes
SCHEMES = [1_000, 4_000, 20_000, 100_000]
CONFIGS = [(1024, np.float32), (512, np.float32)]


def bench(n, d, dtype, reps=15):
    rng = np.random.default_rng(0)
    m = rng.standard_normal((n, d), dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    m = m.astype(dtype)
    q = m[0].astype(np.float32)
    mem = m.nbytes / 1e6
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        s = m.astype(np.float32) @ q if dtype == np.float16 else m @ q
        top = np.argpartition(-s, 10)[:10]
        ts.append(time.perf_counter() - t)
    return mem, float(np.median(ts) * 1000)


def main():
    lines = [f"# Search scaling (NumPy brute force, 1 query, {platform.processor() or platform.machine()})", "",
             "| Schemes | Chunks | Vector | Memory (MB) | Search latency (ms) |", "|---|---|---|---|---|"]
    note = ["", "Memory scales with the bytes per number: float16 halves it and int8 quarters it with no recall loss (see dims_results.md); convert once at load time, because NumPy float16 maths is slow."]
    for sc in SCHEMES:
        n = int(sc * CHUNKS_PER_SCHEME)
        for d, dt in CONFIGS:
            if n * d * 4 > 4e9:      # keep the benchmark inside ~4 GB of RAM
                continue
            mem, ms = bench(n, d, dt)
            lines.append(f"| {sc:,} | {n:,} | {d}d {np.dtype(dt).name} | {mem:,.0f} | {ms:.1f} |")
            print(lines[-1], flush=True)
    Path(__file__).with_name("scale_results.md").write_text("\n".join(lines + note) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
