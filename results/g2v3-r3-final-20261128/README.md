# r3-final: the deployment model (phase 10, 28 November 2026)

**r3-final is the deployment artifact.** It is `r3_component` refitted on all G2 v3 data after G4 and G5, as the [r3 specification](../../docs/predictor-v2/r3-specification.md) section 10 requires. It is **never used for a reported number**: every G3, G4 and G5 result uses the frozen r3 (calibration `78328d22…7e5d`, [G3 record](../g2v3-r3-20261127/README.md)).

## Procedure

- **Same procedure and choices as G3:**
  - the selected model, `r3_component`;
  - its fit, `fit_component`, including the warm-window search over 64 KiB–4 MiB and ∞;
  - no pilot pooling, because the section 1 check failed at G3.
- **Code:** [scripts/prediction/fit_r3_final.py](../../scripts/prediction/fit_r3_final.py).
- **Data:** every G2 v3 request-cell, 22,600 units in all:

  | Part | Units | Source, checked |
  | --- | ---: | --- |
  | Training (T01–T14) | 16,000 | The G3 partition, against its audit hash |
  | Validation (V01–V06) | 3,300 | The G3 inputs and the targets G3 unsealed, against their audit hashes |
  | Evaluation (E01–E06) | 3,300 | The G4 evaluation profiles, built like the partitions |

  Hashes of every input are in the calibration's `provenance`.
- **Source:** the fit ran at commit `1caea32` with the refit script not yet committed. It is committed with this record, unchanged.

## Result

**Calibration:** [calibration_r3_final.json](calibration_r3_final.json), SHA-256 `2cbc23f1b99c73d01e018f05d873b2a19d03491f2078f5c31e8ab81686ab88ba`.

**Against the frozen r3** ([fit_summary.json](fit_summary.json)):

| Item | r3 (G3) | r3-final |
| --- | --- | --- |
| Warm window W | 2,048 KiB | 2,048 KiB |
| Network scale b_c (cloud, bf16, `bf16_zstd`, int8) | 1.011, 1.002, 1.003, 1.003 | 1.009, 1.002, 1.002, 1.003 |
| Clamped terms | none | none |
| Fitting groups and supported (configuration, task, load) combinations | 50 combinations | the same 50 |
| Input support | 4.97–992.7 Mb/s, 5.3–150.5 ms, 2–10 crops | the same |

- **Edge and server terms:** none moves by more than 3% (evaluated at five crops) when validation and evaluation data are added.
- **Request sizes:** unchanged to within a few hundred bytes.

**Using it.** A deployment points the adaptive runner (`prediction/r3/live.py`) at this calibration in place of the frozen one, with the G5 sensing file ([`configs/g5/g2v3_sensing.json`](../../configs/g5/g2v3_sensing.json)).

| File | Content |
| --- | --- |
| [calibration_r3_final.json](calibration_r3_final.json) | The refitted model, with provenance |
| [fit_summary.json](fit_summary.json) | Unit counts per part and the comparison with the frozen r3 |
| [SHA256SUMS](SHA256SUMS) | Checksums |
