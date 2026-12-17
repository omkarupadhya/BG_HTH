# Vector size vs quality (offline, zero API calls)

131 schemes, 1371 chunks, 63 labelled queries. Smaller vectors = first d dimensions of the cached 1024-d vectors, re-normalised.

| dims | storage | n_queries | R@1 | R@5 | MRR@10 | MB per 1,000 schemes | ms/query (search only) |
|---|---|---|---|---|---|---|---|
| 1024 | float32 | 63 | 0.57 | 0.95 | 0.73 | 42.87 | 1.30 |
| 1024 | float16 | 63 | 0.57 | 0.95 | 0.73 | 21.43 | 1.50 |
| 1024 | int8 | 63 | 0.57 | 0.95 | 0.73 | 10.72 | 1.00 |
| 512 | float32 | 63 | 0.57 | 0.98 | 0.73 | 21.43 | 0.90 |
| 512 | float16 | 63 | 0.57 | 0.98 | 0.73 | 10.72 | 0.90 |
| 512 | int8 | 63 | 0.57 | 0.98 | 0.73 | 5.36 | 1.10 |
| 256 | float32 | 63 | 0.48 | 0.89 | 0.63 | 10.72 | 0.90 |
| 256 | float16 | 63 | 0.48 | 0.89 | 0.63 | 5.36 | 0.80 |
| 256 | int8 | 63 | 0.48 | 0.89 | 0.63 | 2.68 | 0.80 |
| 128 | float32 | 63 | 0.32 | 0.78 | 0.53 | 5.36 | 0.70 |
| 128 | float16 | 63 | 0.32 | 0.78 | 0.53 | 2.68 | 0.70 |
| 128 | int8 | 63 | 0.35 | 0.78 | 0.54 | 1.34 | 0.90 |
