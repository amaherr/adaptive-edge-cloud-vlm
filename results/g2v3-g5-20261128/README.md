# G5 on G2 v3: the live r3 adaptive policy on dynamic traces (phase 10, 27–28 November 2026)

**Gate G5r3 passed.** On 1,050 live requests along four traces through the edge, cloud and split win regions, the adaptive policy:
- is **176 ms faster per request than always-cloud** (the best static policy; 95% CI −194 to −161 ms);
- has a **median relative regret of 2.65%** against the per-request oracle (limit 5%);
- **uses all three options**: cloud 404, edge 330 and split (int8) 316 requests (at least 20 each).

All 66 segments are valid and no adaptive request failed. With G4 (SC4) this completes G5r3, and SC5 passes.

Rules: [amendment A9](../../docs/protocols/g2-v3-amendment-a9.md) (G5 on r3) and [amendment A10](../../docs/protocols/g2-v3-amendment-a10.md) (the edge-probe threshold), both written before any G5 measurement. Predictor: `r3_component`, frozen by G3 ([record](../g2v3-r3-20261127/README.md)).

## Setup

| Item | Value |
| --- | --- |
| Code | Commit `5eca379` (A10, the sensing file, the grid pins); `src/` identical to `4c8c921` (A9 and the G5 code) |
| Image | `adaptive-vlm-cloud-v1@sha256:4187f400dd7cd0b0e2f82ab90691ee79d2e294e1ba03d4fc227a429c81436f6a`, built on the edge from `5eca379`; both hosts ran it |
| Grid | [aws_g5_g2v3_traces.json](../../configs/profiles/aws_g5_g2v3_traces.json), SHA-256 `36d31867…4387`; protocol `0e89bdcd…151f9` pinned; clean tree |
| Sensing | [g2v3_sensing.json](../../configs/g5/g2v3_sensing.json): C3 if processes ≥ 2.5, Q if memory ≥ 7,714.4 MiB, C2 if power ≥ 58.40 W; L1 if the edge probe ≥ 24.13 ms |
| Run | 66 segments, 6,300 measured attempts and 396 warmups, from 20:29 UTC on 27 November to 00:51 UTC on 28 November |
| Instance time | About 5.8 h for the pair, including the image builds, references and pilot (about USD 7.5) |

**References.** Both bundles (short and long) were rebuilt for the new source and verified as preflight verifies them ([short](references/short_index.json), [long](references/long_index.json)): 0 mismatches on both GPUs.
- **The cloud's part, and the edge's short same-device run and lossless control,** ran in image `sha256:9e9a3b98…1714`, built from `4c8c921`.
- **The edge's remaining steps** ran in the final image after a concurrent build had pruned the first one: the short int8 control and the whole long task.
- **Why the mix is valid:** the two images have the same `src/` and the same packages, which is what the verifier compares.

**Edge-probe calibration** ([edge_probe_calibration.json](edge_probe_calibration.json)):
- **A9 no-go:** A9's rule gave 22.85 ms, a no-go, because L0 p95 was 23.08 ms.
- **A10 threshold:** 24.13 ms, the midpoint of the L0 maximum (23.11 ms) and the L1 minimum (25.15 ms).
- **A provenance detail:** the sensing file records the calibration's SHA-256 as `41647c33…210b`. That is the copy relayed through SSM, which has one extra trailing newline; the file on the edge (here) is `f1ccfe6e…9270`, with the same content.

## Pilot (A9 section 5): go

One repetition of E03 L0/C0 → L1/C2 → L0/C3 → L0/C3 long ([pilot_analysis.json](pilot_analysis.json)). Pilot data are not G5 data.

| Go criterion | Result |
| --- | --- |
| All segments valid | 4 of 4 |
| Cloud sensing ≥ 99% | 100% |
| Edge sensing ≥ 95% | 100% |
| Median overhead ≤ 50 ms | 22.1 ms |
| Adaptive answer = chosen configuration's answer | 70 of 70 |

## G5 result ([g5_analysis.json](g5_analysis.json))

| Gate condition (A9 section 6) | Result |
| --- | --- |
| Faster than the best static policy (always-cloud): CI upper bound < 0 | **−176.3 ms** (−193.8 to −160.8) |
| Median relative regret ≤ 5% | **2.65%** (P90 9.38%) |
| Each option selected ≥ 20 times | **cloud 404, edge 330, split 316** |
| Every segment valid; no failed adaptive request | **66 of 66; 0** |

**Latency** (mean ms over 1,050 requests; the short task is 780 of them):

| Policy | Mean | Adaptive minus it (ms) |
| --- | ---: | ---: |
| Adaptive | 1,219.9 | — |
| Oracle (hindsight) | 1,195.2 | +24.7 (23.6 to 25.9) |
| Always-int8 | 1,383.5 | −163.6 |
| Always-cloud (best static) | 1,396.2 | −176.3 |
| Always-`bf16_zstd` | 1,433.9 | −214.0 |
| Always-bf16 | 1,464.8 | −244.9 |
| Always-edge | 1,530.4 | −310.5 |

**Choices:**
- **Oracle:** cloud 437, edge 360, int8 239, bf16 13, `bf16_zstd` 1.
- **Adaptive:** cloud 404, edge 330, int8 316.
- **Agreement:** the adaptive policy picks the oracle's configuration for 91.8% of requests.
- **Switching:** it switches configuration 128 times within segments.
- **Bytes on the link:** 506 KB per request, against 140 KB for always-cloud and 1.5 MB for always-int8.

**By trace:**

| Trace | Requests | Adaptive (ms) | Always-cloud (ms) | Oracle (ms) | Adaptive − cloud (ms, 95% CI) | Median relative regret | Top-1 | Choices |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `cloud` (C0 → C2 → C3 → C2 → C0) | 300 | 592 | 690 | 568 | −98 (−110 to −87) | 5.9% | 87.7% | cloud 179, int8 61, edge 60 |
| `task` (short ↔ long at L0/C3) | 180 | 1,431 | 1,856 | 1,409 | −425 (−472 to −376) | 1.7% | 97.2% | edge 120, int8 60 |
| `rate` (20 Mb/s → 1 Gb/s, long at L0/C3) | 210 | 2,702 | 2,857 | 2,681 | −154 (−183 to −126) | 0.8% | 95.7% | int8 165, cloud 45 |
| `mixed` (edge and cloud load) | 360 | 773 | 903 | 744 | −130 (−152 to −109) | 4.2% | 90.3% | cloud 180, edge 150, int8 30 |

**By load state:**

| Load state | Requests | Adaptive − cloud (ms, 95% CI) | Median relative regret | Top-1 | Choices |
| --- | ---: | --- | ---: | ---: | --- |
| L0/C0 | 180 | **+21.6** (20.4 to 23.6) | 7.9% | 99.4% | cloud 179 |
| L1/C0 | 60 | **+34.7** (33.5 to 35.8) | 10.9% | 100% | cloud 60 |
| L0/C2 | 180 | −25.4 (−45.7 to −6.3) | 2.7% | 79.4% | cloud 90, int8 60, edge 30 |
| L1/C2 | 60 | **+40.9** (36.4 to 45.3) | 4.7% | 51.7% | cloud 30, int8 30 |
| L0/C3 | 510 | −345.9 (−427.1 to −281.6) | 1.2% | 97.3% | edge 240, int8 225, cloud 45 |
| L1/C3 | 60 | −208.8 (−272.3 to −144.0) | 2.7% | 91.7% | edge 60 |

**By crop class:**
- Two-crop (525 requests): −219 ms against cloud, median regret 3.9%.
- Multi-crop (525): −133 ms, median regret 2.1%.

**Where the regret comes from:**
- **Sensing is almost exact.** Cloud sensing is 99.8% correct: all C2 and C3 right, and 2 of 240 C0 requests read as C2. Edge sensing is 100% correct.
- **The choices are almost exact.** The label counterfactual (the frozen selector with the true labels) makes the same choice in 99.9% of requests, and its mean regret is only 1.6 ms.
- **So most of the 24.7 ms mean regret is the decision overhead.** Sensing plus selection has a median of 21.5 ms and a p95 of 37.1 ms, and it is part of every adaptive latency.
- **That is why the adaptive policy is 22–35 ms slower than always-cloud at C0.** It makes the same choice as the cloud there, plus the overhead. That cost buys the 98–425 ms gains under load.
- **The one state where the choices themselves cost time is L1/C2** (60 requests, all in the `mixed` trace). The policy sent half of them to the int8 split, where the cloud was usually faster. That state is +41 ms against always-cloud.

**Other results:**
- **Answers:** 1,050 of 1,050 adaptive answers equal the chosen configuration's answer in the same trial.
- **SLA (reported):** 1,500 ms is met by 72.9% of adaptive requests. That covers both tasks; the long task takes about 2.7 s by design.

## Interruption

**One, at segment 40 of 66** (23:01 UTC on 27 November). Starting the C3 cloud load on the cloud timed out after 120 s in SSM, before any attempt of that segment. The driver resumed the run (auto-resume 1 of 3), and the segment ran and passed. No segment was invalid and none was archived.

## Data

| Copy | Location |
| --- | --- |
| S3 mirror (2,567 objects) | `s3://<artifact bucket>/cloud-v1/edge/g5v3-full/`: references, pilot, campaign, calibrations, supervisor logs and both analyses |
| Archive | `…/g5v3-full/archive/g2v3-g5-20261128.tar.gz`, 5.9 MB, SHA-256 `8e938ad11bba6af4457d1e39ddda9aaf93d3118f577a0baea2fcf6f7ded9f925` |
| Local (not tracked) | `artifacts/g5v3/` |

Re-running `scripts/campaign/analyze_g5_r3.py` on the local copy at commit `5eca379` reproduces [g5_analysis.json](g5_analysis.json) exactly. Both instances were stopped after the mirror was verified.

## Files

| File | Content |
| --- | --- |
| [g5_analysis.json](g5_analysis.json) | The A9 analysis and gate: latency, regret, paired differences, breakdowns, sensing, overhead, choices |
| [pilot_analysis.json](pilot_analysis.json) | The pilot's analysis (the go/no-go) |
| [edge_probe_calibration.json](edge_probe_calibration.json) | The 60 + 60 edge-probe samples and the A4 rule's no-go |
| [segments.json](segments.json), [status.json](status.json) | Validity per segment; the supervisor's final status |
| [rate_verification.json](rate_verification.json), [host_preflight.json](host_preflight.json), [network_baseline.json](network_baseline.json) | Preflight checks |
| [references/](references/) | The two rebuilt reference bundle indexes |
| [SHA256SUMS](SHA256SUMS) | Checksums |
