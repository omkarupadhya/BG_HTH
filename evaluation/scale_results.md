# Search scaling (NumPy brute force, 1 query, x86_64)

| Schemes | Chunks | Vector | Memory (MB) | Search latency (ms) |
|---|---|---|---|---|
| 1,000 | 10,500 | 1024d float32 | 43 | 1.7 |
| 1,000 | 10,500 | 512d float32 | 22 | 0.9 |
| 4,000 | 42,000 | 1024d float32 | 172 | 12.7 |
| 4,000 | 42,000 | 512d float32 | 86 | 5.7 |
| 20,000 | 210,000 | 1024d float32 | 860 | 62.7 |
| 20,000 | 210,000 | 512d float32 | 430 | 31.8 |
| 100,000 | 1,050,000 | 512d float32 | 2,150 | 184.8 |

Memory scales with the bytes per number: float16 halves it and int8 quarters it with no recall loss (see dims_results.md); convert once at load time, because NumPy float16 maths is slow.
