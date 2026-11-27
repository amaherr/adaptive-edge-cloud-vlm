# G2 v3 protocol, amendment A9: G5 on r3, the live adaptive policy on dynamic traces

**Dated 27 November 2026.** Written after G4 passed ([record](../../results/g2v3-g4-20261127/README.md)) and before any G5 measurement. Like the G2 v2 amendment A4, this is a separate file, so the pinned [protocol](g2-v3-protocol.md) (SHA-256 `0e89bdcd…151f9`) and the frozen campaign grid stay unchanged.

**Two stages:**
- **Now:** the rules, traces, metrics, gate and pilot are fixed here.
- **After the pilot:** the edge-probe threshold is filled in by the rule in section 5. Then `configs/g5/g2v3_sensing.json` and the G5 grid are committed and pinned by hash before the G5 run starts.

## 1. Purpose

G4 showed, offline and with the true load labels, that the frozen r3 predictor and the selector come within 0.0% median regret of the measured oracle on unseen networks and requests. G5 runs the same predictor and selector **live** (protocol section 12.4):
- the system senses the network, the edge load and the cloud load itself;
- the state changes along traces through all three win regions: cloud-load steps C0 → C2 → C3, task switches short ↔ long, a rate ramp up to the highest verified rate, and image streams that change crop class;
- sensing, prediction and selection costs are part of the measured latency.

Gate G5r3 is SC4 (G4, passed) together with SC5 (section 6).

## 2. System under test

**Predictor.** `r3_component`, frozen by G3:
- calibration SHA-256 `78328d221be761ddc094d89d53ede48d2fd14c0e8649df473b4aa2093c137e5d`;
- copied unchanged to `configs/g5/g2v3_calibration_r3_component.json`;
- run by `prediction/r3/live.py`.

**Selector.** `scheduler.selector.select` over the five G2 v3 configurations, exactly as in G4.

**Pre-execution inputs:**
- task, from the segment;
- crop count from the image size, and image bytes.

They come from `configs/g5/g2v3_task_features-{short,long}.json`, copies of the r3 feature bundles.

**Sensing**, fresh before every decision (`scheduler/sensing.py`). The cloud rules come from the r3 training partition and are built by `scripts/campaign/build_g5_sensing.py` into `configs/g5/g2v3_sensing_template.json`. Rules are checked in order:

| Input | Rule | Basis (training, the previous response's cloud state) |
| --- | --- | --- |
| C3 | `gpu_compute_processes` ≥ **2.5** | C2 p95 = 2, C3 p05 = 3; **deviation from r3 section 9**, below |
| Q | `gpu_memory_used_mib` ≥ **7,714.4** | C0 p95 = 5,326.9, Q p05 = 10,102; 0 of 14,400 C0 and Q attempts misclassified; memory first on the tie with process count (r3 section 9) |
| C2 | GPU power ≥ **58.40 W** | C0 p95 = 51.2 W, C2 p05 = 65.7 W (r3 section 9) |
| C0 | otherwise, or no usable power reading | The source is recorded |
| Edge load (L0 or L1) | The A4/A4a timing probe (128 × 128 bf16 multiplies, 80 repetitions, synchronised after each): L1 iff the probe takes at least the pilot threshold (section 5) | Recalibrated on the G2 v3 edge |
| Uplink goodput, RTT | The pre-segment iperf3 and echo probe | Used as measured |

- **Cloud-state age:** the cloud state comes from the background sampler (A4b), polled every 1 s. A state older than 5 s is recorded as `stale_state` and counted.

**Deviation from r3 section 9: the C3 reading.**
- **What section 9 says:** it puts C3 on the C2 power reading.
- **Why that fails on G2 v3:** on G2 v3 training, C2 and C3 draw the same power. C2 runs 65.7–72.2 W and C3 65.4–72.3 W (5th–95th percentiles).
- **The frozen rule's training accuracy:** with its power threshold of 68.79 W, the ordered classifier is right for **40.6% of C2** attempts and **64.9% of C3** attempts.
- **The A9 rule:** choose C3's reading among power, memory, compute processes and utilization. The threshold on each is the midpoint of the C2 attempts' 95th percentile and the C3 attempts' 5th percentile. The reading chosen is the one whose complete ordered classifier (C3, then Q, then C2) misclassifies the fewest training attempts of all four levels. Ties go to power, then that order.
- **The result:** process count is chosen, with 285 of 32,000 attempts misclassified. All 285 are C0 power spikes that the frozen rule shares. The classifier is right for 97.6% of C0 and 100% of C2, C3 and Q.
- **Why not memory:** memory separates C2 from C3 as well, but at that threshold it reads every Q attempt as C3, because Q is checked after C3.
- **When this was decided:** the rule and the choice were fixed on training data before any G5 measurement, and the frozen rule's numbers are reported with it.

**No hysteresis, no minimum dwell**, as A4: decisions are per request.

**Live failure handling**, as A4:
- A request with no feasible configuration fails and is recorded.
- A missing cloud state is taken as C0, and its source is recorded.

## 3. Execution

**The adaptive placement.** As in A4:
- Every measured request of a segment runs the five fixed configurations and the adaptive policy back to back, in a seeded random order.
- One excluded warmup per placement and segment.

**Segments and traces** ([aws_g5_g2v3_traces.json](../../configs/profiles/aws_g5_g2v3_traces.json)):
- A segment is one state (condition, edge load, cloud load, task) and runs as one sub-block. It uses that task's evaluation request IDs: 20 short or 10 long, one repetition.
- Every segment's request stream mixes two-crop and multi-crop images in the seeded order: the short task has 10 of each. So the crop class changes from request to request within every segment.

| Trace | What changes | Segments, in order |
| --- | --- | --- |
| `cloud` | Cloud-load steps | E03 short at L0: C0 → C2 → C3 → C2 → C0 |
| `task` | Task switches under heavy cloud load | E04 at L0/C3: short → long → short → long |
| `rate` | Rate ramp to the highest verified rate | Long task at L0/C3: E01 (20 Mb/s) → E02 (35) → E06 (100) → E05 (150) → E03 (175) → E04 (750) → G01 (1,000) |
| `mixed` | Edge and cloud load together | E05 short: L0/C0 → L0/C2 → L1/C2 → L1/C3 → L0/C3 → L1/C0 |

- **G01** (1,000 Mb/s, 5 ms) is a G5-only condition, the top of the ramp. 1,000 Mb/s passed the phase 8 rate verification.
  - It uses the evaluation request IDs through G5 copies of the two split files (`vqa_split_v3_g5.json`, `vqa_split_v3_long_g5.json`), which add G01 to the evaluation conditions and change nothing else.
- **Repetitions and order:** three repetitions. Within each, the four traces run in an order shuffled with seed **9311**; segments keep their order.
- **Size:** 66 segments, 6,300 measured attempts and 396 warmups.
- **Validity:** every segment passes the main campaign's validity gates (protocol section 8, with the rate, slow-start and C3 checks). The cloud-load gate ignores adaptive requests that ran on the edge. An invalid segment is rerun once as a whole (two attempts in all).
- **Source change:** two bounded start-up retries, found in the main campaign, are added before G5:
  - a fresh iperf3 run when one returns no summary, at most three runs;
  - a check, in a fresh process, that the edge sees a CUDA GPU before the model loads, at most six checks 10 s apart.

  The source change invalidates the reference bundles' source hash, so the image is rebuilt from the freeze commit of this amendment and both references (short and long) are rebuilt and verified before the pilot.

**Time and cost.** The main campaign ran at about 1,800 attempts per hour, and long-task attempts take about three times as long as short ones. The run is estimated at 4–5 h, plus about 3 h for the image, references and pilot, so about USD 10–12 of instance time. That is within the protocol's USD 150 ceiling.

## 4. Metrics and analysis

`scripts/campaign/analyze_g5_r3.py` (`prediction/r3/g5.py`) computes, per measured adaptive request:
- **Oracle:** the fastest of the request's five fixed attempts (hindsight).
- **Adaptive regret:** adaptive latency minus the oracle's.
- **Paired difference with each fixed configuration.**
- **Label counterfactual:** the frozen selector rerun offline with the true load labels and the same probe. It separates sensing error from prediction error.

**Reported:**
- **Latency:** mean, p50 and p95 for the adaptive policy, every fixed configuration and the oracle. SLA success at 1,500 ms is reported for the short task only.
- **Regret:** median and P90 relative regret, mean regret with a cluster-bootstrap 95% CI (request IDs; seed 1707, 2,000 resamples), and top-1 agreement.
- **Breakdowns:** by trace, task, load state, crop class and segment.
- **Sensing:** accuracy against the true segment labels, the confusion by true level, and cloud-state sources (`stale_state` included).
- **Overhead:** median and p95 of sensing plus selection.
- **Choices:** switches within segments, the choice distribution and each option's count.
- **Answers:** whether each adaptive answer equals the chosen configuration's answer in the same trial.
- **Transfer:** bytes per request.

## 5. Pilot and go/no-go

The pilot runs after the new image is built and both references are rebuilt.

**1. Edge probe calibration** (`scripts/campaign/calibrate_edge_probe.py`, on the edge, inside the image, under the campaign's edge load `aws_levels_v1.json` L1):
- 60 probes at L0 and 60 at L1, 0.25 s apart.
- Threshold = √(median L0 × median L1). **Go** iff p95(L0) < threshold < p05(L1).
- On a go, it writes `configs/g5/g2v3_sensing.json` from the template with the threshold.

**2. Pilot trace** ([aws_g5_g2v3_pilot.json](../../configs/profiles/aws_g5_g2v3_pilot.json)): one repetition of E03 L0/C0 short → L1/C2 short → L0/C3 short → L0/C3 long. **Go** iff:
- all four segments are valid;
- cloud sensing accuracy is at least 99% and edge sensing accuracy at least 95% on the adaptive requests;
- the median adaptive overhead is at most 50 ms;
- every adaptive answer equals the chosen configuration's answer.

**3. On a no-go:** a dated amendment before any G5 data is collected.

Pilot data are never G5 data.

## 6. Gate G5r3

G5 passes if all of these hold over the whole run:
1. **Faster than the best static policy:** the paired mean of adaptive minus always-cloud latency is negative, with the upper end of its 95% CI below 0. The best static policy is `cloud/raw_image`, chosen on the validation cells (G4 `best_static.json`).
2. **Close to the oracle:** the median relative regret against the per-request oracle is at most **5%**.
3. **Uses all three options:** the adaptive policy selects the edge, the cloud and the split, each in at least **20** measured requests.
4. **Reliable:** every segment is valid, and no adaptive request failed.

- **SC5** is conditions 1 and 3.
- **G5r3** is SC4 (G4) and this gate.
- Every section 4 metric is reported, pass or fail. There is no refitting or retuning after the G5 run starts.

## 7. Disclosure

- **How the traces were chosen:** they use evaluation conditions and request IDs whose cell winners G4 has already reported. They were chosen so that the oracle's choice changes along each trace, which is the point of a dynamic test.
- **Why G5 is still a fresh test:** it measures new live latencies with a predictor, selector and sensing rules fixed before any G5 data existed, and nothing is fitted on G5 data.
- **What is not fixed in advance:** one threshold comes from the pilot (the edge probe), by the rule above. One sensing rule deviates from the frozen r3 specification (section 2), for a reason shown on training data alone.
