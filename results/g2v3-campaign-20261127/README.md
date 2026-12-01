# G2 v3 main campaign (26–27 November 2026)

**Gate G2v3 passed.** All **316 sub-blocks are valid** and all **45,200 measured attempts** finished with status `ok`. Every sub-block passed the section 8 validity gates and the new rate, C3 and tenant gates. Four tenant sub-blocks needed a second attempt, as the protocol allows (see "Invalid attempts" below).

## Run

- **Grid:** [g2v3_grid.json](../../configs/campaigns/g2v3_grid.json), frozen after the pilot ([amendment A8](../../docs/protocols/g2-v3-protocol.md)). Grid SHA-256 `b5b63d3b…f706`, protocol SHA-256 `0e89bdcd…151f9` (pinned).
- **Code:** commit `0e7bcb7` (tag `g2v3-freeze`), clean tree. Image `adaptive-vlm-cloud-v1@sha256:8c3b1291f319eaa295f1f3718013ab3c8e33faa422e53da8c65445d03fb32cfb`, built from that commit.
- **Size:** 45,200 measured and 1,580 warm-up attempts. Configuration order is interleaved and seeded per request, as in the pilot.
- **Preflight:** passed on 26 November at 08:23 UTC. That covered the rates ([rate_verification.json](rate_verification.json)), the slow-start setting and the GPU correctness smoke on all three placements. Host checks are in [host_preflight.json](host_preflight.json).
- **Time:** first sub-block finished at 08:28 UTC on 26 November, last at 10:33 UTC on 27 November. Instance time was about 25 h over two watchdog sessions: 08:02–22:03 and 23:40–10:4x UTC. The pilot projected about 28 h. Measured pace was about 1,800 attempts per hour.

## Interruptions

None of these changed the data. The supervisor resumes from its checkpoint, and a sub-block counts only once it passes its validity report.

| When (UTC) | Event | Effect |
| --- | --- | --- |
| 26 Nov 20:05 | The operator's AWS session expired, so the local session driver could no longer stop the run before the 14 h watchdog | The watchdog stopped both instances at 22:03. One sub-block (`V02-L0-r0`) was cut off; it was resumed and validated after the restart |
| 26 Nov 23:46 | `T10-L0-long-C2-r0`: benchmark exited 2 within seconds, before writing any attempt | Resumed manually; valid. The container log was not kept; see the next rows |
| 27 Nov 01:36 | `T02-L1-r0`: the pre-sub-block iperf3 run (cloud to edge) returned JSON without `sum_received`, so `network.measure()` raised `KeyError` | Auto-resumed; valid |
| 27 Nov 07:49 | `E06-L1-C2-r1`: benchmark exited 2, with `No CUDA GPUs are available` on the edge | Auto-resumed; valid |

The 23:46 failure had the same exit code and timing as the 07:49 one, so it was very likely the same transient edge GPU error. Both code paths fail closed. Bounded retries for the iperf3 summary and for CUDA initialization were added afterwards, before G5 (deviation D8); the frozen campaign code was not changed.

## Invalid attempts ([invalid.json](invalid.json))

The supervisor archived four invalid first attempts, and every one passed on its second attempt. All four are tenant-load (Q) sub-blocks at edge load L1. Each failed the same gate: 60 s tenant utilization below the 45–55% band.

| Sub-block | Tenant utilization |
| --- | ---: |
| `T02-L1-Q-r0` | 44.9% |
| `V03-L1-Q-r1` | 43.9% |
| `E03-L1-Q-r1` | 44.9% |
| `T02-L1-Q-r1` | 43.6% |

Q was calibrated with the edge idle (52.8%). Under L1 the tenant sits closer to the band's floor, which the G4 analysis should note when it reads the Q cells.

## Validity ([subblocks.json](subblocks.json))

| Item | Value |
| --- | ---: |
| Sub-blocks valid | 316 / 316 |
| Measured attempts | 45,200 / 45,200 |
| Status counts | `ok`: 45,200 |
| Benchmark restarts inside sub-blocks | 0 |
| Warnings / cleanup errors | none / none ([status.json](status.json)) |

## Data

| Copy | Location |
| --- | --- |
| S3 mirror (9,897 objects) | `s3://<artifact bucket>/cloud-v1/edge/g2v3-main-full/campaign/`, with supervisor logs under `logs/` |
| Archive | `…/g2v3-main-full/archive/g2v3-campaign-20261127.tar.gz`, 29.4 MB, SHA-256 `5b2364d6c6679e09c5342fc209730f81320a9dfff1784c2226061a2d1dbd5ade` |
| Local copy (not tracked) | `artifacts/g2v3-main/` |

The per-sub-block checkpoints also went to `cloud-v1/edge/g2v3/` as each sub-block passed. Both instances were stopped once the mirror was verified.

## Files

| File | Content |
| --- | --- |
| [subblocks.json](subblocks.json) | Validity, reasons, restarts, measured attempts and completion time per sub-block |
| [invalid.json](invalid.json) | The four archived invalid attempts and their reasons |
| [status.json](status.json) | The supervisor's final status |
| [rate_verification.json](rate_verification.json), [network_baseline.json](network_baseline.json), [host_preflight.json](host_preflight.json) | Preflight rate checks, the unshaped baseline and host checks |
| [SHA256SUMS](SHA256SUMS) | Checksums |
