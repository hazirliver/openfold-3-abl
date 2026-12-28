# Trainer waits after collation at depth 8

Each draw is one rank on one update from 221–400. Wait starts at the later of the trainer request and worker collation end. It ends when the iterator returns. Last arrival selects the last rank to enter the first gradient reduction on each update.

Early draws finished collation at least 5 s before the request. They exclude updates 394–400 so all seven later draws are observable. Phases identify what the same worker was doing for a later draw at wait start. MSA means multiple sequence alignment preparation. Unmarked time may include other work.

| Run | Draws selected | Count | Mean ms | Median ms | p95 ms | Over 500 ms | MSA / selected | MSA / waits over 500 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prefetch-8-markers | All | 1440 | 162.17 | 134.28 | 378.63 | 37 | 577/1440 (40.1%) | 35/37 (94.6%) |
| prefetch-8-markers | Last arrival | 180 | 277.72 | 202.34 | 763.71 | 24 | 93/180 (51.7%) | 23/24 (95.8%) |
| prefetch-8-markers | Early | 1329 | 165.86 | 137.38 | 384.87 | 36 | 567/1329 (42.7%) | 35/36 (97.2%) |
| prefetch-8-markers | Early · MSA | 567 | 215.71 | 172.77 | 527.76 | 35 | — | — |
| prefetch-8-markers | Early · Structure | 340 | 147.75 | 150.03 | 228.72 | 1 | — | — |
| prefetch-8-markers | Early · Template | 26 | 164.50 | 166.70 | 253.46 | 0 | — | — |
| prefetch-8-markers | Early · Collate | 5 | 155.01 | 195.77 | 209.99 | 0 | — | — |
| prefetch-8-markers | Early · Unmarked | 391 | 109.53 | 110.01 | 159.34 | 0 | — | — |
| prefetch-8-markers | Early in all runs | 1299 | 166.42 | 137.74 | 386.09 | 35 | 549/1299 (42.3%) | 34/35 (97.1%) |
| prefetch-8-ipc | All | 1440 | 163.37 | 134.03 | 360.45 | 40 | 589/1440 (40.9%) | 36/40 (90.0%) |
| prefetch-8-ipc | Last arrival | 180 | 274.64 | 199.53 | 756.38 | 21 | 87/180 (48.3%) | 18/21 (85.7%) |
| prefetch-8-ipc | Early | 1325 | 166.02 | 136.39 | 378.10 | 39 | 574/1325 (43.3%) | 36/39 (92.3%) |
| prefetch-8-ipc | Early · MSA | 574 | 212.17 | 164.75 | 571.27 | 36 | — | — |
| prefetch-8-ipc | Early · Structure | 375 | 152.02 | 151.12 | 237.09 | 3 | — | — |
| prefetch-8-ipc | Early · Template | 17 | 162.39 | 158.75 | 297.85 | 0 | — | — |
| prefetch-8-ipc | Early · Collate | 2 | 68.64 | 68.64 | 115.64 | 0 | — | — |
| prefetch-8-ipc | Early · Unmarked | 357 | 107.24 | 110.86 | 155.04 | 0 | — | — |
| prefetch-8-ipc | Early in all runs | 1299 | 166.32 | 136.72 | 379.52 | 38 | 564/1299 (43.4%) | 35/38 (92.1%) |
| pack-perms-ipc | All | 1440 | 49.71 | 30.12 | 142.75 | 14 | 578/1440 (40.1%) | 14/14 (100.0%) |
| pack-perms-ipc | Last arrival | 180 | 116.34 | 47.90 | 527.61 | 12 | 87/180 (48.3%) | 12/12 (100.0%) |
| pack-perms-ipc | Early | 1303 | 50.87 | 30.93 | 147.94 | 14 | 555/1303 (42.6%) | 14/14 (100.0%) |
| pack-perms-ipc | Early · MSA | 555 | 76.83 | 34.80 | 325.48 | 14 | — | — |
| pack-perms-ipc | Early · Structure | 352 | 36.48 | 36.39 | 61.23 | 0 | — | — |
| pack-perms-ipc | Early · Template | 29 | 35.79 | 36.04 | 52.79 | 0 | — | — |
| pack-perms-ipc | Early · Collate | 3 | 29.49 | 35.55 | 37.16 | 0 | — | — |
| pack-perms-ipc | Early · Unmarked | 364 | 26.57 | 26.43 | 37.01 | 0 | — | — |
| pack-perms-ipc | Early in all runs | 1299 | 50.97 | 30.95 | 148.12 | 14 | 552/1299 (42.5%) | 14/14 (100.0%) |
| msa-readinto-ipc | All | 1440 | 146.51 | 129.37 | 263.30 | 24 | 505/1440 (35.1%) | 19/24 (79.2%) |
| msa-readinto-ipc | Last arrival | 180 | 240.62 | 177.38 | 699.83 | 17 | 81/180 (45.0%) | 12/17 (70.6%) |
| msa-readinto-ipc | Early | 1354 | 148.45 | 131.10 | 266.96 | 23 | 501/1354 (37.0%) | 19/23 (82.6%) |
| msa-readinto-ipc | Early · MSA | 501 | 185.17 | 159.59 | 417.63 | 19 | — | — |
| msa-readinto-ipc | Early · Structure | 316 | 153.91 | 154.10 | 257.60 | 2 | — | — |
| msa-readinto-ipc | Early · Template | 32 | 172.63 | 172.05 | 260.50 | 0 | — | — |
| msa-readinto-ipc | Early · Collate | 1 | 131.15 | 131.15 | 131.15 | 0 | — | — |
| msa-readinto-ipc | Early · Unmarked | 504 | 107.03 | 110.56 | 153.68 | 2 | — | — |
| msa-readinto-ipc | Early in all runs | 1299 | 147.23 | 130.13 | 265.69 | 21 | 478/1299 (36.8%) | 17/21 (81.0%) |

Early in all runs selects rank and update pairs early in every run.

## Measured trainer IPC

Only runs with IPC receipts appear below. Means cover the entire fetch. Unpickling includes descriptor receipt. The share divides total descriptor time by total unpickle time.

| Run | Draws selected | Count | Poll ms | Receive ms | Unpickle ms | Descriptor ms | Descriptors per draw | Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prefetch-8-ipc | All | 1440 | 39.57 | 0.35 | 161.41 | 145.67 | 380.65 | 90.2% |
| prefetch-8-ipc | Last arrival | 180 | 314.47 | 0.37 | 264.39 | 236.66 | 427.49 | 89.5% |
| prefetch-8-ipc | Early | 1325 | 0.05 | 0.36 | 165.32 | 149.34 | 380.23 | 90.3% |
| prefetch-8-ipc | Early · MSA | 574 | 0.05 | 0.36 | 211.46 | 195.00 | 381.10 | 92.2% |
| prefetch-8-ipc | Early · Structure | 375 | 0.05 | 0.36 | 151.33 | 132.95 | 381.44 | 87.9% |
| prefetch-8-ipc | Early · Template | 17 | 0.05 | 0.34 | 161.72 | 146.43 | 392.53 | 90.5% |
| prefetch-8-ipc | Early · Collate | 2 | 0.04 | 0.38 | 67.93 | 59.07 | 278.50 | 87.0% |
| prefetch-8-ipc | Early · Unmarked | 357 | 0.05 | 0.35 | 106.56 | 93.78 | 377.55 | 88.0% |
| prefetch-8-ipc | Early in all runs | 1299 | 0.05 | 0.36 | 165.63 | 149.59 | 380.11 | 90.3% |
| pack-perms-ipc | All | 1440 | 52.94 | 0.35 | 47.93 | 43.58 | 66.00 | 90.9% |
| pack-perms-ipc | Last arrival | 180 | 423.02 | 0.37 | 107.16 | 102.47 | 66.00 | 95.6% |
| pack-perms-ipc | Early | 1303 | 0.05 | 0.35 | 50.18 | 45.79 | 66.00 | 91.3% |
| pack-perms-ipc | Early · MSA | 555 | 0.05 | 0.35 | 76.14 | 71.73 | 66.00 | 94.2% |
| pack-perms-ipc | Early · Structure | 352 | 0.05 | 0.35 | 35.79 | 31.27 | 66.00 | 87.4% |
| pack-perms-ipc | Early · Template | 29 | 0.05 | 0.37 | 35.09 | 30.90 | 66.00 | 88.1% |
| pack-perms-ipc | Early · Collate | 3 | 0.06 | 0.38 | 28.76 | 24.63 | 66.00 | 85.6% |
| pack-perms-ipc | Early · Unmarked | 364 | 0.05 | 0.35 | 25.88 | 21.66 | 66.00 | 83.7% |
| pack-perms-ipc | Early in all runs | 1299 | 0.05 | 0.35 | 50.28 | 45.89 | 66.00 | 91.3% |
| msa-readinto-ipc | All | 1440 | 13.21 | 0.37 | 145.40 | 129.38 | 380.65 | 89.0% |
| msa-readinto-ipc | Last arrival | 180 | 105.37 | 0.38 | 236.76 | 212.26 | 427.27 | 89.7% |
| msa-readinto-ipc | Early | 1354 | 0.05 | 0.37 | 147.73 | 131.52 | 380.99 | 89.0% |
| msa-readinto-ipc | Early · MSA | 501 | 0.05 | 0.38 | 184.43 | 166.64 | 383.31 | 90.4% |
| msa-readinto-ipc | Early · Structure | 316 | 0.05 | 0.38 | 153.18 | 135.56 | 384.55 | 88.5% |
| msa-readinto-ipc | Early · Template | 32 | 0.05 | 0.37 | 171.91 | 157.64 | 371.91 | 91.7% |
| msa-readinto-ipc | Early · Collate | 1 | 0.04 | 0.41 | 130.45 | 115.56 | 401.00 | 88.6% |
| msa-readinto-ipc | Early · Unmarked | 504 | 0.05 | 0.37 | 106.33 | 92.44 | 376.99 | 86.9% |
| msa-readinto-ipc | Early in all runs | 1299 | 0.05 | 0.37 | 146.51 | 130.29 | 380.11 | 88.9% |

These overlaps cannot establish a cause or predict training speed.
