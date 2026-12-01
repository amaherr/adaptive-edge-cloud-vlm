# G2 v3 testbed setup: the AWS testbed and the checks before the pilot (25 November 2026)

The first two AWS sessions before the pilot ([amendment A6](../../docs/protocols/g2-v3-protocol.md)). Every AWS resource of the test run (G2 v2+) was deleted on 21 November, so the testbed was rebuilt from the Terraform stacks. **No pilot or campaign attempt has been measured yet.**

## The testbed

| Item | Value |
| --- | --- |
| Account, region, zone | the project account, us-east-1, us-east-1d |
| Edge | `g6f.2xlarge`: NVIDIA L4-6Q (¼ L4 vGPU) |
| Cloud | `g6.xlarge`: NVIDIA L4 |
| Host image | `ami-0891da2f18b879e4c` (recipe 1.1.0, GRID driver 580.159.03), built and tested by EC2 Image Builder |
| Container image | `adaptive-vlm-cloud-v1@sha256:34c4745ba785730216910d6e88ce9b1da0a722f474edfd7eeacc3403607a5158`, built on the edge from commit `a3a314b`; both hosts run it |
| Dataset on both hosts | 313 files (every manifest and 280 COCO images), checked against `SHA256SUMS`; model cache 3,681 MiB, verified |
| Link setting | `net.ipv4.tcp_slow_start_after_idle = 0` on both hosts (A1 rule 1), set persistently in `/etc/sysctl.d` |

- **Cloud capacity:** `g6.xlarge` had no capacity in us-east-1d at first. A retry loop got it on the fifth attempt, about 8 minutes later.
- **Watchdog stop:** the idle watchdog stopped both instances once, before the heartbeat keepers ran. Nothing was lost.

**Budget, a deviation from A6 rule 6.** The rule sets the budget to P + 150 USD with the stop at P + 140, where P is the spend before the testbed setup. Cost Explorer gave P = USD 67.88. The account owner chose to keep the tighter USD 180 budget instead, with alerts at 60, 110 and 150 and the instance stop at USD 165. G2 v3 therefore has about USD 97 before the stop rather than 140. Phases 8–10 are estimated at USD 60–70.

## Checks (all passed)

**Gate L1, warm transfers** (A1 rule 4; [warm_transfer.json](checks/warm_transfer.json)):
- **Setup:** on the edge host's kernel, netem added 10 ms each way (20 ms RTT); 20 transfers of the 2,986,476-byte tensor frame, with 1 s idle between them.
- **Result:** warm median **27.3 ms**, cold **167.9 ms**; warm saves 141 ms. Gate L1 is now complete.

**Same-device references** (`heterogeneous-v3`; [short](references/short_index.json), [long](references/long_index.json)):
- **Proofs:** both GPUs, all 80 short and 40 long requests, **0 mismatches**.
- **Controls:** the bf16 and int8 control runs over protocol version 2 are bound into the bundles.

**int8 confirmation** (A2 rule 8, judged by A7; [confirmation.json](int8_confirmation/confirmation.json)), pooled over 220 questions (200 calibration with P1, 20 validation requests) on the cloud's L4:

| Scoring | Lossless | int8 | Drop |
| --- | ---: | ---: | ---: |
| Unchanged | 54.82% | 54.95% | −0.14 pp |
| Lowercased | 79.82% | 79.95% | −0.14 pp |

**99.1%** of the answers are identical. **int8 stays admitted**; both sets also pass on their own.

**Codec times on the campaign hosts** (A1 rule 3; [edge](checks/codec_edge.json), [cloud](checks/codec_cloud.json)), on 40 calibration images:
- **Coding:** `bf16-planes-zstd-v1` is bit-exact, with ratio 0.711, saving 863,724 bytes.
- **Times:** encode on the edge 13.2 ms (median), decode on the cloud 4.3 ms.
- **N7 threshold:** 863,724 × 8 bits ÷ 17.5 ms ≈ **395 Mb/s**, recomputed for these hosts. `bf16_zstd` is predicted to beat the bf16 split only below it. On the development host it was 564 Mb/s.

## Still to do before the main campaign

- **Calibration:** C3 and Q.
- **Preflight:** the rate verification at 300–1,000 Mb/s runs in it.
- **Pilot and gate WR**, then the freeze.

## Files

| File | Content |
| --- | --- |
| `checks/` | Warm transfer check, codec times per host |
| `references/` | The two reference bundle indices; the bundles are on the hosts and in S3 |
| `int8_confirmation/` | Decision, per set and pooled, and every set's official-format answers and scores |
| `SHA256SUMS` | Checksums |
