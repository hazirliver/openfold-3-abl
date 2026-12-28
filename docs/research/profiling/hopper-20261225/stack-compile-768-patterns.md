# Repeated GPU work at 768 tokens

Job 9359, rank 0, updates 233–237. Times are summed device milliseconds per update for kernels issued in the named host phase. They include queued work. Use clean paired runs to measure speedups.

Each row groups one anonymized kernel and launch geometry. Operation and type hints come from symbol text. They cannot establish tensor shape, the direction of a cast or its necessity. The last columns show the most expensive adjacent pair on the same stream and the middle kernel’s time in that context. Those milliseconds are already in the row total. Adjacency ignores transfers and fills and does not establish a dependency.

## Backward · copy or cast

8 leading shapes cover 496.6 of 656.1 ms/update (75.7%).

| ID | Grid / block | Hint | Calls/update | ms/update | Before → after | ms in context |
|---|---|---|---:|---:|---|---:|
| `b6bd650f` | 147456 / 128 | copy bf16 | 396.0 | 148.24 | Copy or cast → Copy or cast | 35.76 |
| `f428dd0b` | 294912 / 128 | copy fp32 | 144.0 | 86.43 | Pointwise → Copy or cast | 19.80 |
| `6d64df32` | 73728 / 128 | copy bf16 fp32 | 467.0 | 67.73 | Copy or cast → GEMM | 10.64 |
| `4f807c08` | 147456 / 128 | cast path fp32 | 260.0 | 60.75 | GEMM → Copy or cast | 16.82 |
| `6d64df32` | 294912 / 128 | copy bf16 fp32 | 92.0 | 53.72 | Reduction → Copy or cast | 14.04 |
| `6d64df32` | 18432 / 128 | copy bf16 fp32 | 877.0 | 32.75 | Copy or cast → GEMM | 5.74 |
| `4f807c08` | 589824 / 128 | cast path fp32 | 28.0 | 26.12 | GEMM → Copy or cast | 22.41 |
| `f428dd0b` | 73728 / 128 | copy fp32 | 241.0 | 20.86 | Pointwise → Copy or cast | 3.62 |

## Backward · pointwise

8 leading shapes cover 697.2 of 909.1 ms/update (76.7%).

| ID | Grid / block | Hint | Calls/update | ms/update | Before → after | ms in context |
|---|---|---|---:|---:|---|---:|
| `b292436b` | 73728 / 128 | add bf16 | 936.0 | 136.99 | GEMM → Copy or cast | 46.40 |
| `c3bd36e3` | 1179648 / 128 | add fp32 | 48.0 | 127.18 | Pointwise → Softmax | 103.43 |
| `91297a91` | 294912 / 128 | mul fp32 | 122.0 | 108.83 | Pointwise → Copy or cast | 20.62 |
| `0fc33ee9` | 147456 / 128 | mul bf16 fp32 | 516.0 | 101.99 | Dropout → Pointwise | 30.54 |
| `b5355c23` | 294912 / 128 | mul bf16 fp32 | 156.0 | 91.23 | GEMM → Copy or cast | 30.46 |
| `b5355c23` | 73728 / 128 | mul bf16 fp32 | 336.0 | 49.89 | Copy or cast → Pointwise | 15.53 |
| `4a2d2d2f` | 294912 / 128 | mul fp32 | 36.0 | 42.14 | Copy or cast → Softmax | 28.09 |
| `333c8ef7` | 73728 / 128 | add fp32 | 133.0 | 38.95 | Copy or cast → Pointwise | 7.06 |

## Pairformer · copy or cast

8 leading shapes cover 59.5 of 62.7 ms/update (94.9%).

| ID | Grid / block | Hint | Calls/update | ms/update | Before → after | ms in context |
|---|---|---|---:|---:|---|---:|
| `4f807c08` | 147456 / 128 | cast path fp32 | 124.8 | 29.15 | Pointwise → Layer normalization | 29.15 |
| `6d64df32` | 73728 / 128 | copy bf16 fp32 | 124.8 | 18.28 | Layer normalization → Copy or cast | 18.28 |
| `b6bd650f` | 4608 / 128 | copy bf16 | 249.6 | 3.61 | Copy or cast → Attention | 3.61 |
| `4f807c08` | 576 / 128 | cast path fp32 | 624.0 | 2.22 | Softmax → GEMM | 0.56 |
| `4f807c08` | 1152 / 128 | cast path fp32 | 499.2 | 2.17 | Pointwise → Triangle multiplication | 0.61 |
| `6d64df32` | 16 / 128 | copy bf16 fp32 | 1248.0 | 1.97 | GEMM → GEMM | 0.79 |
| `6d64df32` | 144 / 128 | copy bf16 fp32 | 624.0 | 1.17 | Copy or cast → GEMM | 0.24 |
| `6d64df32` | 576 / 128 | copy bf16 fp32 | 374.4 | 0.97 | Pointwise → GEMM | 0.33 |

## Pairformer · pointwise

8 leading shapes cover 348.0 of 350.2 ms/update (99.4%).

| ID | Grid / block | Hint | Calls/update | ms/update | Before → after | ms in context |
|---|---|---|---:|---:|---|---:|
| `0fc33ee9` | 147456 / 128 | mul bf16 fp32 | 624.0 | 122.78 | Dropout → Pointwise | 73.59 |
| `b5355c23` | 294912 / 128 | mul bf16 fp32 | 124.8 | 73.11 | GEMM → Copy or cast | 73.11 |
| `b292436b` | 73728 / 128 | add bf16 | 499.2 | 72.93 | Pointwise → Layer normalization | 36.48 |
| `b5355c23` | 73728 / 128 | mul bf16 fp32 | 249.6 | 37.16 | Activation → Copy or cast | 37.16 |
| `5cc60e65` | 147456 / 128 | add bf16 | 124.8 | 29.10 | Pointwise → Layer normalization | 29.10 |
| `863859df` | 18432 / 128 | add fp32 | 249.6 | 11.54 | Pointwise → Softmax | 6.85 |
| `0fc33ee9` | 576 / 128 | mul bf16 fp32 | 249.6 | 0.75 | Activation → Copy or cast | 0.40 |
| `fd91aefd` | 576 / 128 | add bf16 | 249.6 | 0.63 | Layer normalization → Pointwise | 0.63 |
