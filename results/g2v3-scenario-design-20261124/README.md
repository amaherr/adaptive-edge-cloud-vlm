# G2 v3 scenario design (24 November 2026)

**Gate W1: passed.** The win-region simulator reproduces all 22 measured winners of the pilot's evaluation cells. Every option keeps declared scenarios whose predicted margin clears the rule of [G2 v3 protocol](../../docs/protocols/g2-v3-protocol.md) sections 5 and 10. The predictions use the pilot's measured terms only; no GPU and no AWS were used.

## How it was made

```bash
.venv/bin/python scripts/analysis/whatif_split.py all
```

| File | Content |
| --- | --- |
| [pilot_inputs.json](pilot_inputs.json) | Every pilot input with its source and SHA-256: the frozen r2 component calibration, r2 validation P90 errors, the evaluation-cell oracle, request features, measured decode slowdown and the unshaped base RTT |
| [backtest.json](backtest.json) | The 22 pilot evaluation cells, predicted and measured |
| [margins.csv](margins.csv) | Every candidate cell of the G2 v3 grid under three configuration sets, with predicted medians, winner, runner-up, margin and threshold |
| [scenarios.json](scenarios.json) | The declared scenarios evaluated, the per-option counts, gate W1, predicted evaluation wins and the N predictions |
| [SHA256SUMS](SHA256SUMS) | Checksums of the files above |

The model is [`win_region.py`](../../src/adaptive_vlm/evaluation/win_region.py): the frozen r2 component terms (edge stage and cloud server linear in crop count, network `a + b·phi`, residual), extended with these stated assumptions:

- **Warm connections:** no handshake and no slow start, so the network term is `a + b·(RTT + bytes/rate)` with the pilot's `a` and `b`.
- **Long task under cloud load:** the pilot measured the long task at C0 only. At C2 its server time is the C0 time, plus the short task's C2 penalty, plus 31 extra decode tokens times the measured decode slowdown. The slowdown is 15.0–15.3 ms per token: 16.7–17.0 ms at C0 against 32.0 ms at C2, from 2,880 short-task rows per configuration.
- **C3:** the added cloud penalty is a multiple of C2's, the same for every remote configuration and task. The multiple is solved from the protocol's target, a short `cloud/raw_image` server time 5.5× its C0 time, at the median crop count (9). It comes out at 2.02, so C3 adds about twice C2's penalty. The edge is unaffected.
- **Compact codec:** the protocol's at-most-150 KB lossy payload is predicted from the int8 terms with 150,000 bytes and an assumed 10 ms of encode plus decode. `bf16_zstd`, `cloud/jpeg_lossy` and the tenant load Q need measurements from the transport, codec-screen and testbed steps and are not predicted.

**Margin rule.** A cell qualifies when the predicted margin of the winner over the best configuration of another option is at least 3× the predictor's P90 error, and at least 50 ms. The P90 error is the r2 validation P90 absolute percentage error, pooled over both tasks (cloud 3.97%, edge 6.04%, bf16 split 1.35%, int8 1.50%), applied to each of the two configurations' predicted latency; the larger counts. The per-task validation errors are smaller for the long task (cloud 1.45%, int8 0.94%). They are reported as a sensitivity only, because the pooled error is the conservative reading of the frozen rule.

**Population.** Cells are predicted over the pilot's 120 short-task images (24 two-crop, 96 multi-crop), by crop class. The G2 v3 manifest was drawn later, in the requests step.

## Backtest on the pilot's evaluation cells

The 22 pilot evaluation cells (E01–E05, short and long, L0/L1 × C0/C2) were predicted with cold connections and the five pilot configurations, over each cell's evaluation request IDs:

| | Reproduced |
| --- | ---: |
| Winner over all configurations | 22 of 22 |
| Winner over lossless configurations | 22 of 22 |

The largest error of a predicted cell median against the measured one is 3.8% (`edge/full`). The r2 terms were fitted on training data only. Gate W1 asks for at least 95%.

## Declared scenarios

Each scenario is judged on the configuration set it was declared for: lossless (`edge/full`, `cloud/raw_image`, bf16 split); int8 (those plus int8, which passed the pilot's quality rule); or compact (those plus the hypothetical 150 KB codec).

| ID | Scenario | Set | Cells | Predicted wins | Qualifying | Of which evaluation | Margins of the wins (ms) | Kept |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| WC | Cloud: C0, ≥ 15 Mb/s | int8 | 112 | 112 | 112 | 28 | 106–1,075 | Yes |
| WE | Edge: C2/C3, L0, short, ≤ 15 Mb/s or ≥ 100 ms RTT | int8 | 22 | 17 | 12 | 2 | 17–687 | Yes |
| WS1 | Lossless split: long, L0/C3, ≥ 500 Mb/s | lossless | 6 | 6 | 3 | 1 | 213–349 | Yes |
| WS2 | int8 split: long, L0/C3, ≥ 100 Mb/s | int8 | 14 | 14 | 4 | 1 | 167–358 | Yes |
| WS3 | int8 split: long, 2-crop, L0/C2, ≥ 100 Mb/s | int8 | 7 | 7 | 0 | 0 | 40–122 | No |
| WS4 | Compact split: short, 2-crop, L1/C2, ≥ 80 Mb/s | compact | 15 | 15 | 0 | 0 | 48–53 | No |
| WS5 | Lossless split: short, 2-crop, L1/C2, ≥ 500 Mb/s | lossless | 3 | 3 | 0 | 0 | 17–40 | No |

- **The split's qualifying cells** are the two-crop images on the long task at L0/C3, at 400 Mb/s and above: T10, T11, V04 and E04 for int8, and T10, T11 and E04 for the lossless split. On multi-crop images the split is predicted to win the same cells by 202–245 ms. That falls below the 354 ms threshold that the cloud's 3.97% error sets on a ~3 s latency.
- **Per option:** cloud 112 qualifying cells, edge 12, split 4 (3 lossless, 4 lossy). Each option has at least two, so W1 passes on the stricter reading of at least two cells per option as well as the protocol's.
- **Not kept:** WS3, WS4 and WS5. Their cells stay in the grid and are still measured; they are judged by regret, not by winner. WS4 depends on a codec that the lossy codec screen had not yet admitted, and WS5 was expected to fail the rule (protocol section 5).

## What this predicts for the main campaign

**Evaluation cells (68 per configuration set).** On the int8 set, the predicted winners are cloud in 46, edge in 14 and split in 8. Of these, 36, 8 and 1 clear the margin rule.

- **SC1 for the split is the thin point.** The protocol judges an outright win by the paired 95% CI of the measured margin, not by this screen. The split is predicted to win 8 evaluation cells, by 45–355 ms, so two outright split wins are plausible. Only E04-L0-C3-long-2-crop clears the conservative screen, though.
- **The two near-misses** are E03-L0-C3-long-2-crop (306 ms against a 319 ms threshold) and E04-L0-C3-long-multi-crop (241 against 354).

**N predictions, as the simulator sees them:**

| ID | Predicted outcome |
| --- | --- |
| N1: split never wins a multi-crop cell at C0 | Holds |
| N2: edge never wins a long-task cell | Holds |
| N3: edge wins every short-task L0/C3 cell | Holds (20 of 20) |
| N4: L1/C3 short-task cells are contested (under 100 ms) | Holds in 16 of 20 cells. At T02 and T04 (15 and 45 Mb/s) the edge leads by 114–366 ms |

These are model predictions, not results. The main campaign tests them.

## Limits

- The C3, warm-connection and long-task-under-load terms are extrapolations; the pilot's validation error does not cover them. The pilot gate (WR) measures every kept scenario before the main run.
- Rates above 200 Mb/s are outside the r2 fit's support (5–200 Mb/s).
- The decode slowdown and base RTT come from the pilot's training profiles and campaign baseline, which are archived data, not files in this repository. Their hashes are in `pilot_inputs.json`.
