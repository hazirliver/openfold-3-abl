# Two-host decoder quality at 384 tokens

Panel 9435 evaluated 9392 → 9393. Panel 9488 evaluated 9468 → 9469. Both used step 400 checkpoints, four targets, five rollouts and evaluation seeds 0–4. Higher weighted selection and lower RMSD are better.

Across orders, mean selection was 0.889844 for bounded and 0.888136 for the decoder. Mean RMSD was 1.014354 and 1.016939, respectively.

Within each order the change is decoder minus bounded. The order average weights the two paired changes equally. Repeats subtract the original endpoint from the reversed run of the same setting. Seed columns show selection changes. Only aggregate RMSD is available.

| Contrast | Jobs | Δ selection | Δ RMSD | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Lower / tied / higher |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bounded first | 9393 − 9392 | -0.001109 | +0.005971 | -0.003564 | +0.000015 | -0.000805 | -0.000778 | -0.000412 | 4 / 0 / 1 |
| Decoder first | 9468 − 9469 | -0.002308 | -0.000800 | +0.002235 | -0.004490 | -0.001455 | +0.000162 | -0.007993 | 3 / 0 / 2 |
| Order average | Both pairs | -0.001708 | +0.002586 | -0.000664 | -0.002237 | -0.001130 | -0.000308 | -0.004203 | 5 / 0 / 0 |
| Bounded repeat | 9469 − 9392 | +0.000544 | -0.005087 | -0.001138 | +0.004402 | -0.000360 | -0.000080 | -0.000106 | 4 / 0 / 1 |
| Decoder repeat | 9468 − 9393 | -0.000656 | -0.011858 | +0.004661 | -0.000104 | -0.001010 | +0.000861 | -0.007688 | 3 / 0 / 2 |

The mean selection changes were negative in both orders. The mean RMSD changes had opposite signs. Across the five matched evaluation seeds, selection was lower in both orders for 2, higher in both for 0, opposite in sign for 3 and tied in at least one order for 0. Signs use unrounded values.

Each setting has two training endpoints from parent 8433 with training seed 42, 2×8 GPUs and prefetch depth 12. Placement matched within each pair and differed between pairs. Order, placement and run variation cannot be separated. Evaluation seeds reuse each checkpoint. These descriptive changes establish neither significance nor equivalence.

## Background delivery with the bounded reader

Panel 9545 compares 9515 → 9516. The reader is fixed at depth 12. The three synchronous bounded endpoints 9392, 9469 and 9515 span 0.001321 in mean selection.

| Delivery | Selection | RMSD | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synchronous | 0.888795 | 1.009673 | 0.884703 | 0.881697 | 0.894502 | 0.886586 | 0.896485 |
| Background | 0.888732 | 1.015619 | 0.888961 | 0.882640 | 0.893521 | 0.886634 | 0.891907 |
| Change | -0.000062 | +0.005946 | +0.004257 | +0.000943 | -0.000982 | +0.000048 | -0.004578 |

## Prefetch depth with bounded background delivery

Panel 9629 compares checkpoints trained on 3,200 matched draws across 16 ranks. Depth 16 ran first. The change subtracts the fresh depth 12 control (9603) from depth 16 (9602). The five evaluation seeds reuse one checkpoint per depth.

| Depth | Selection | RMSD | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 (9603) | 0.888779 | 1.009728 | 0.884951 | 0.881771 | 0.893654 | 0.887063 | 0.896454 |
| 16 (9602) | 0.888974 | 1.017505 | 0.885988 | 0.880370 | 0.893140 | 0.887518 | 0.897852 |
| 16 − 12 | +0.000195 | +0.007777 | +0.001037 | -0.001401 | -0.000514 | +0.000455 | +0.001398 |

At fixed depth 12, the two background delivery endpoints (9603 − 9516) differed by +0.000046 in mean selection and -0.005891 in mean RMSD. This cross-run comparison provides context for endpoint variation.
