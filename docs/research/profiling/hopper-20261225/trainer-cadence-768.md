# A 13.5-update timing pattern at 768 tokens

In the eight exploratory pairs, 424 of 1440 holdout updates fell near predicted peaks. Their mean time difference was **+337.0 ms**. Shifting by half a cycle gave -248.5 ms.

Each update contributes the mean time, mean counter energy and estimated idle time across its GPUs. Idle time averages each rank’s seconds times its inactive fraction. A collective wait can register as active.

For each arm, number steps 221–400 from t = 0. In steps 221–310 subtract the mean time for that recycle count. With residual y and θ = 2πt/13.5, peak phase in updates is 13.5 × atan2(Σy sin θ, Σy cos θ)/(2π).

In steps 311–400 mark updates strictly within two steps of a predicted peak, wrapping every 13.5 steps. Subtract the mean of unmarked holdout updates with the same recycle count in that arm. The shifted comparison moves the peaks by 6.75 steps and recomputes its reference groups. These groups include the original peaks, so the contrasts are dependent.

Deltas average over marked updates. All ms divides the summed timing contrast by all holdout updates. ΔJ/Δs divides summed energy differences by summed time differences. This ratio is unstable near zero and does not measure power during a specific phase.

## Discovery arms

The period was chosen after exploring these traces, including holdout steps. Arms reuse schedules and nearby updates can be correlated.

| Job · role · seed · GPUs | Phase | Marked | Δ ms | Δ J/GPU | ΔJ/Δs W | Δ idle ms | All ms | Shifted n | Shifted Δ ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [9725](group-index-batch-768-power.json) · control · 42 · 8 | +5.57 | 24/90 | +367.1 | +50.2 | +136.8 | +160.2 | +97.9 | 28 | -278.1 |
| [9726](group-index-batch-768-power.json) · indexed · 42 · 8 | +5.93 | 24/90 | +363.2 | +55.0 | +151.5 | +70.1 | +96.9 | 28 | -211.8 |
| [9874](group-index-batch-768-reverse-power.json) · control · 42 · 8 | +5.45 | 25/90 | +330.3 | +70.8 | +214.5 | +332.5 | +91.7 | 28 | -264.7 |
| [9873](group-index-batch-768-reverse-power.json) · indexed · 42 · 8 | +5.83 | 24/90 | +408.5 | +78.6 | +192.5 | +108.5 | +108.9 | 28 | -280.6 |
| [9812](tpf-dual-768-power.json) · original · 42 · 8 | +2.36 | 28/90 | +237.6 | +51.9 | +218.5 | +251.6 | +73.9 | 27 | -231.4 |
| [9811](tpf-dual-768-power.json) · tiles · 42 · 8 | +2.56 | 27/90 | +448.5 | +71.2 | +158.7 | +212.5 | +134.5 | 27 | -288.7 |
| [9783](group-index-batch-768-seed43-power.json) · control · 43 · 8 | +5.67 | 24/90 | +232.1 | +46.7 | +201.2 | +146.5 | +61.9 | 28 | -206.1 |
| [9784](group-index-batch-768-seed43-power.json) · indexed · 43 · 8 | +5.55 | 24/90 | +268.8 | +19.3 | +71.9 | +179.6 | +71.7 | 28 | -191.8 |
| [9939](stack-seed43-plain-adds-768-power.json) · original · 43 · 8 | +2.07 | 28/90 | +454.8 | +93.6 | +205.8 | +73.9 | +141.5 | 26 | -202.2 |
| [9940](stack-seed43-plain-adds-768-power.json) · fused · 43 · 8 | +2.25 | 28/90 | +383.1 | +66.3 | +173.1 | +167.4 | +119.2 | 26 | -207.8 |
| [9836](tpf-dual-seed43-768-power.json) · original · 43 · 8 | +1.91 | 28/90 | +248.5 | +47.5 | +191.1 | +56.8 | +77.3 | 26 | -238.3 |
| [9837](tpf-dual-seed43-768-power.json) · tiles · 43 · 8 | +1.63 | 28/90 | +317.4 | +56.4 | +177.7 | +65.6 | +98.7 | 26 | -181.6 |
| [9888](group-index-batch-768-2x8-power.json) · control · 42 · 16 | +2.31 | 28/90 | +352.1 | +45.3 | +128.6 | +134.9 | +109.5 | 27 | -384.3 |
| [9889](group-index-batch-768-2x8-power.json) · indexed · 42 · 16 | +1.88 | 28/90 | +294.7 | +18.0 | +60.9 | +79.3 | +91.7 | 26 | -179.9 |
| [9893](group-index-batch-768-2x8-seed43-power.json) · control · 43 · 16 | +2.32 | 28/90 | +236.3 | +23.0 | +97.5 | -2.5 | +73.5 | 27 | -286.3 |
| [9892](group-index-batch-768-2x8-seed43-power.json) · indexed · 43 · 16 | +2.45 | 28/90 | +446.4 | +61.5 | +137.7 | +163.0 | +138.9 | 27 | -335.7 |
| Pooled | — | 424/1440 | +337.0 | +53.5 | +158.6 | +136.1 | +99.2 | 433 | -248.5 |

## Prospective two-node ordered additions

Both arms met the prediction that the marked time contrast would be positive and exceed the shifted contrast. This pair stays separate from discovery.

| Job · role · seed · GPUs | Phase | Marked | Δ ms | Δ J/GPU | ΔJ/Δs W | Δ idle ms | All ms | Shifted n | Shifted Δ ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [9955](stack16-adds-768-power.json) · original · 42 · 16 | +2.24 | 28/90 | +268.9 | +38.5 | +143.3 | +60.9 | +83.6 | 26 | -209.0 |
| [9954](stack16-adds-768-power.json) · fused · 42 · 16 | +2.31 | 28/90 | +295.4 | +40.4 | +136.7 | +71.2 | +91.9 | 27 | -280.8 |
| Pooled | — | 56/180 | +282.1 | +39.5 | +139.9 | +66.1 | +87.8 | 53 | -245.6 |

Input size, host pauses, peer waits, sensor averaging and the position of host timing boundaries can affect these comparisons. The pattern does not identify a cause or establish a recoverable speedup.
