### Arrival gaps at the eight late deliveries in job 9602

Each row uses the same eight rank and update pairs. The gap measures seconds between consecutive receiver arrivals. A positive refill lead means the call that queued this draw returned before the previous arrival.

| Run | Reader | Eight gaps, sum (s) | Refill lead, min–max (s) | Late of 8 | Late of 2,880 | Refill first of 2,880 |
|---|---|---:|---:|---:|---:|---:|
| 9602 | Training, bounded D16 | 94.114 | 55.53–75.48 | 8 | 8 | — |
| 9603 | Training, bounded D12 | 92.482 | 39.73–54.85 | 7 | 13 | — |
| 9548 | CPU, bounded D12 | 96.351 | 44.80–57.41 | 7 | 65 | 2231 |
| 9548 | CPU, bounded D16 | 95.249 | 50.35–73.80 | 4 | 5 | 2279 |
| 9557 | CPU, wide D12 | 82.675 | 12.02–39.10 | 0 | 0 | 1743 |
| 9557 | CPU, wide D12 with overlap | 81.268 | 5.57–34.33 | 0 | 0 | 1608 |

All eight refills returned before the previous arrival in every run. Training retained paired refill intervals only on affected steps. Late means the batch arrived after the actual request.

The eight cases were selected after observing stalls on ranks 8 and 9. CPU runs replayed job 9516 on one host with fixed deadlines and no rank barriers. Arrival gaps include worker and IPC time together. Summing them across ranks cannot establish a training speedup.
