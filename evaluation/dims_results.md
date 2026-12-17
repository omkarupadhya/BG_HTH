# Vector size vs quality (offline, zero API calls)

1072 schemes, 11487 chunks, 63 labelled queries. Smaller vectors = first d dimensions of the cached 1024-d vectors, re-normalised.

| dims | storage | n_queries | R@1 | R@5 | MRR@10 | MB per 1,000 schemes | ms/query (search only) |
|---|---|---|---|---|---|---|---|
| 1024 | float32 | 63 | 0.54 | 0.86 | 0.68 | 43.89 | 4.10 |
| 1024 | float16 | 63 | 0.54 | 0.86 | 0.68 | 21.95 | 4.00 |
| 1024 | int8 | 63 | 0.54 | 0.86 | 0.68 | 10.97 | 4.30 |
| 512 | float32 | 63 | 0.54 | 0.86 | 0.68 | 21.95 | 2.60 |
| 512 | float16 | 63 | 0.54 | 0.86 | 0.68 | 10.97 | 2.50 |
| 512 | int8 | 63 | 0.54 | 0.86 | 0.68 | 5.49 | 2.50 |
| 256 | float32 | 63 | 0.41 | 0.73 | 0.55 | 10.97 | 2.00 |
| 256 | float16 | 63 | 0.41 | 0.73 | 0.55 | 5.49 | 2.10 |
| 256 | int8 | 63 | 0.41 | 0.73 | 0.55 | 2.74 | 1.90 |
| 128 | float32 | 63 | 0.25 | 0.65 | 0.41 | 5.49 | 1.60 |
| 128 | float16 | 63 | 0.25 | 0.65 | 0.41 | 2.74 | 1.60 |
| 128 | int8 | 63 | 0.27 | 0.67 | 0.42 | 1.37 | 1.70 |
