# G2 v3 pilot and gate WR (phase 8, 25–26 November 2026)

**Gate WR passed on the first round**, so no adjustment round was needed. Edge, cloud and split each win pilot cells outright, and the target of one lossless and one lossy split win is met. The grid is frozen on this basis ([amendment A8](../../docs/protocols/g2-v3-protocol.md)). Pilot data are discarded afterwards and are never campaign data (section 11).

The testbed and the checks before the pilot are in [g2v3-phase8-setup-20261125](../g2v3-phase8-setup-20261125/README.md).

## Calibration (section 4.3; system targets only)

Both ran with the cloud unshaped and the edge idle.

| Load | Rule | Probes | Chosen |
| --- | --- | --- | --- |
| C3 | First candidate whose short-task `cloud/raw_image` server-time median is 5.0–6.0× C0 (272 ms) | C3a (1 × 1,024 MiB, 20/0 ms): 974 ms, 3.58×. C3b (2 × 512 MiB, 20/0 ms): 1,476 ms, **5.43×** | **C3b**; C3c never ran ([c3.json](calibration/c3.json)) |
| Q | Fewest tenants first; think time halved until the 60 s NVML utilization is 50 ± 5% | One tenant: 86% at 0 ms, 9.9% at 2,000, 18% at 1,000, 29% at 500, 45% at 250, 62% at 125, **52.8% at 187.5 ms** | **1 tenant, 187.5 ms** ([tenants.json](calibration/tenants.json)) |

**Rates** (section 4.2, A4 rule 3; [rate_verification.json](rate_verification.json)): every declared rate passed both ways, at an unshaped RTT of 0.12 ms, so no rate falls back.

| Target (Mb/s) | 300 | 400 | 500 | 750 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Achieved (Mb/s) | 297.8 | 397.1 | 496.4 | 744.5 | 992.7 |

## Pilot

- **Run:** [aws_pilot_grid_g2v3.json](../../configs/profiles/aws_pilot_grid_g2v3.json) on the calibrated levels, image `sha256:34c4745b…` from commit `a3a314b`.
- **Size:** **4,000** measured and 200 warm-up attempts in 2 h 31 min.
- **Validity:** all **40 sub-blocks valid on their first attempt**, with no restarts ([subblocks.json](subblocks.json), [status.json](status.json)).

## Gate WR ([gate_wr.json](gate_wr.json))

Per cell and crop class, with paired margins and cluster-bootstrap 95% CIs (section 12.2, amendment A6 rule 4). Medians in ms.

| Option | Cells won outright | Where | Margins |
| --- | ---: | --- | --- |
| Split, lossless | 6 | Long task, L0/C3, on T06 (150 Mb/s), T10 (500) and T11 (1,000), both crop classes | 87–332 ms |
| Split, int8 | 6 | The same cells, lossy oracle | 143–341 ms |
| Edge | 7 | Short task at C3 (T02, T10 at L0; T10 at L1, multi-crop), and two-crop at C2 (T02, T12) | 11–667 ms |
| Cloud | 26 | Every C0 cell, the Q cells, and multi-crop at C2 | 41–730 ms |

**The split's cells:**

| Cell | Split (lossless) | Cloud | Edge | Lossless margin (CI) | int8 margin (CI) |
| --- | ---: | ---: | ---: | --- | --- |
| T06 long L0/C3, two-crop | 2,454 (`bf16_zstd`) | 2,686 | 3,128 | 227 (221–228) | 277 (270–281) |
| T06 long L0/C3, multi-crop | 2,893 (`bf16_zstd`) | 2,981 | 3,573 | 87 (84–99) | 143 (129–151) |
| T10 long L0/C3, two-crop | 2,355 (bf16) | 2,665 | 3,119 | 307 (303–309) | 327 (326–330) |
| T10 long L0/C3, multi-crop | 2,793 (`bf16_zstd`) | 2,964 | 3,564 | 166 (153–170) | 184 (179–195) |
| T11 long L0/C3, two-crop | 2,331 (bf16) | 2,662 | 3,124 | 332 (330–335) | 341 (338–345) |
| T11 long L0/C3, multi-crop | 2,768 (bf16) | 2,963 | 3,543 | 191 (186–198) | 203 (196–209) |

## Predictions against the pilot (training cells; not the main-run test)

| ID | Prediction | Pilot |
| --- | --- | --- |
| WS1 | Lossless split, long L0/C3, ≥ 500 Mb/s: about 190 ms on multi-crop, more on two-crop | 166 and 191 ms multi-crop, 307 and 332 ms two-crop; also wins at 150 Mb/s |
| WS2 | int8 split, long L0/C3, ≥ 100 Mb/s: about 135 ms multi-crop | 143–203 ms multi-crop |
| WE | Edge, C2/C3 at L0, short, ≤ 15 Mb/s or ≥ 100 ms RTT | Wins at C3 and on two-crop at C2. On multi-crop at C2 the cloud wins by 59 ms (T02) and 41 ms (T12) |
| N3 | Edge wins every short L0/C3 cell | Holds (T02, T10) |
| N4 | L1/C3 short cells contested, under 100 ms | Holds: margins of 11 ms (multi-crop) and −4 / +21 ms (two-crop), the latter not outright |
| N7 | `bf16_zstd` beats bf16 only below about 395 Mb/s | Holds: ahead by 141 ms at 45 Mb/s and 26 ms at 150; tied or behind by 0–10 ms at 500 and 1,000 |

**The tenant load (Q)** slows the cloud's multi-crop short task from 284 ms to 506 ms, but the cloud still wins every Q cell.

## Pace check (section 13)

- **Pilot pace:** 4,000 attempts in 2.51 h, about 1,590 attempts per hour.
- **Main run:** 45,200 attempts projects to **about 28 h**, under the 45 h limit, so nothing is cut. At about USD 1.28 per hour that is roughly USD 36.

## Files

| File | Content |
| --- | --- |
| [gate_wr.json](gate_wr.json) | Every cell's winner, runner-up, medians and margin in both oracles; the WR decision |
| [calibration/](calibration/) | The C3 and Q calibration records |
| [rate_verification.json](rate_verification.json) | The preflight's fast-rate checks |
| [subblocks.json](subblocks.json), [status.json](status.json), [network_baseline.json](network_baseline.json) | Validity per sub-block, the final status and the unshaped baseline |
| [SHA256SUMS](SHA256SUMS) | Checksums |
