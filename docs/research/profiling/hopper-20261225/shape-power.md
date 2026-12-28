# BF16 throughput and board power on one H100

GPU activity reached 100% in **200/200** sustained samples. The software power cap flag appeared in **126/200**. The enforced limit was 700 W. Activity alone cannot establish Tensor Core use.

Each CUDA Graph repeated one operation on preallocated buffers. Each job ran the shapes in table order and then in reverse. Rates are TFLOP/s for matrix products and logical TB/s for ADD. A multiply-add counts twice. ADD counts two reads and one write. Physical HBM traffic may differ.

## Short windows and training traces

[Job 9331](shape-power.json) used ≥0.5 s warmup and ≥1.25 s timing. Ranges span two windows per shape. GPU activity and SM clock come from one midpoint reading per window.

| N · operation | Trace µs | Graph µs | Rate | GPU % | SM MHz | Energy W |
|---|---:|---:|---:|---:|---:|---:|
| 384 · 128→128 | 24.86 | 31.08–31.09 | 155.39–155.47 | 100 | 1980 | 641.6–680.2 |
| 384 · 128→512 | 69.69 | 74.53 | 259.31–259.33 | 100 | 1665–1860 | 658.7–709.2 |
| 384 · 512→128 | 67.43 | 67.81–67.90 | 284.66–285.03 | 100 | 1440–1560 | 669.8–678.2 |
| 384 · BMM | 40.29 | 44.54–44.94 | 322.56–325.45 | 100 | 1545–1590 | 724.9–728.4 |
| 384 · ADD | — | 38.48 | 2.94 | 100 | 1980 | 522.0–559.2 |
| 768 · 128→128 | 103.79 | 110.14–110.18 | 175.41–175.47 | 100 | 1980 | 665.5–719.7 |
| 768 · 128→512 | 276.42 | 279.38–279.57 | 276.53–276.71 | 100 | 1455–1605 | 724.9–735.2 |
| 768 · 512→128 | 250.90 | 253.89–254.53 | 303.73–304.50 | 100 | 1500–1605 | 712.4–725.0 |
| 768 · BMM | 181.82 | 217.84–221.09 | 524.50–532.33 | 100 | 1320–1425 | 706.8–718.1 |
| 768 · ADD | — | 147.36 | 3.07 | 100 | 1980 | 533.3–537.1 |

Arrows give input and output widths for N² rows. BMM multiplies 128 pairs of N × N matrices. ADD uses N² × 128 dense inputs.

The [training census](shape-census.json) estimates µs per product from rank 0 cuEq scopes on updates 233–237 including checkpoint replay. Those scopes do not isolate ADD. BMM layouts, clocks and cache reuse can differ. These comparisons cannot predict training speedup.

Energy deltas implied more than 700 W in 10/20 short windows. Short counter intervals can disagree with the enforced power limit.

## Sustained repeats at 768

[Job 9332](shape-sustain.json) used ≥2 s warmup and ≥6 s timing. A and B identify the two orders. Each window includes 25 readings about 250 ms apart.

| N · operation | Order | Graph µs | Rate | GPU % | SM MHz | Direct W | Energy W | Cap flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 768 · 128→128 | A | 110.13 | 175.50 | 100 | 1950–1980 | 690.8 | 690.6 | 1/25 |
| 768 · 128→128 | B | 110.17 | 175.43 | 100 | 1785–1890 | 698.3 | 696.9 | 25/25 |
| 768 · 128→512 | A | 279.51 | 276.59 | 100 | 1575–1650 | 699.2 | 697.4 | 25/25 |
| 768 · 128→512 | B | 279.62 | 276.48 | 100 | 1500–1695 | 698.9 | 697.5 | 25/25 |
| 768 · BMM | A | 218.47 | 530.80 | 100 | 1320–1350 | 698.8 | 696.7 | 25/25 |
| 768 · BMM | B | 219.14 | 529.17 | 100 | 1230–1395 | 698.7 | 699.4 | 25/25 |
| 768 · ADD | A | 147.50 | 3.07 | 100 | 1980 | 570.8 | 570.1 | 0/25 |
| 768 · ADD | B | 147.50 | 3.07 | 100 | 1980 | 572.8 | 572.1 | 0/25 |

Direct W averages NVML power readings by trapezoidal integration. Energy W divides the energy change by its own elapsed time. The largest absolute difference was 2.1 W. The driver can smooth power readings. Flags count samples and give no duration.

At 90% of the limit (630 W), 6/8 windows met the threshold by direct power and 6/8 by energy.

The largest rate spread between orders was 1.49% for short windows and 0.31% for sustained windows, relative to the lower rate for each shape.
