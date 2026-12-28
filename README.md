# Q3 Protein Secondary Structure Prediction (CPU-Bound)

CPU-bound Q3 secondary structure (`H`, `E`, `C`) prediction built on frozen cached `esm2_t12_35M_UR50D` last-2-layer representations, a 3-seed `HybridQ3Head` ensemble, and falsification logs for `v4`.

![Q3 Secondary Structure Prediction](prediction_sample.png)

## Champion Results (v3 Ensemble)

- **Seeds:** `42`, `1337`, `2026` (`HybridQ3Head`)
- **Test Accuracy:** `0.8698`
- **Test Macro F1:** `0.8570`
- **Validation Macro F1:** `0.8442`
- **Per-Class Test F1:** `H` `0.879` ? `E` `0.816` (`P: 0.828`, `R: 0.803`) ? `C` `0.876`
- **Strand Dynamics:** `E -> C` `1010`, `C -> E` `735`, mean `E` run length `4.765` (DSSP truth `3.847`)

## v4 Falsifications

| Run | Val Macro F1 | Test Acc | Test Macro F1 | Test E Len (true 3.847) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| v3 Ensemble (`argmax`) | `0.8442` | `0.8698` | `0.8570` | `4.765` | Champion |
| v4 Phase 1 (Viterbi) | `0.8448` | `0.8695` | `0.8568` | `4.832` | Rejected (`trans_scale=0.0` on val) |
| v4 Phase 2 (`PairFoldQ3-NoMap`) | `0.8381` | `0.8643` | `0.8515` | `4.530` | Rejected (`promoted=False`) |

## Key Files

- `train_head_v3.py` ? `CachedQ3Dataset`, `HybridQ3Head`, collation
- `run_phase1_viterbi.py` ? Frozen `v3` decoding ablation (`checkpoints/q3_head_v4/phase1_viterbi.json`)
- `run_phase2_pairfold.py` ? `PairFoldQ3-NoMap` experiment (`checkpoints/q3_head_v4/phase2_pairfold.json`)
- `plot_prediction.py` ? Renders `prediction_sample.png`
