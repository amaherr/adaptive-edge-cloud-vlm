# G2 v3 protocol, amendment A10: the G5 edge-probe threshold

**Dated 27 November 2026.** Written after the G5 edge-probe calibration was a no-go under [amendment A9](g2-v3-amendment-a9.md) section 5, and before any G5 pilot or trace measurement. A9 requires a dated amendment in that case.

## What happened

The calibration (`scripts/campaign/calibrate_edge_probe.py`, inside image `sha256:9e9a3b98…1714` on the G2 v3 edge) took 60 probes at L0 and 60 under the campaign's L1 edge load, 0.25 s apart.

| Level | p05 (ms) | Median (ms) | p95 (ms) | Range (ms) |
| --- | ---: | ---: | ---: | --- |
| L0 | 16.38 | 17.13 | 23.08 | up to 23.11 |
| L1 | 25.53 | 30.47 | 40.94 | from 25.15 |

- **The A4 rule:** its threshold, √(median L0 × median L1), is 22.85 ms. The go condition fails because p95(L0) = 23.08 ms is above it.
- **Where the overlap comes from:** the L0 probes form two clusters, most around 17 ms and 12 of 60 at 23.0–23.1 ms. The A4 threshold falls inside the upper cluster, so it would read about 20% of unloaded requests as loaded.
- **The levels still separate:** no L0 sample reaches the lowest L1 sample.

## The change

**Threshold:** the midpoint of the L0 maximum and the L1 minimum, **24.13 ms** (23.112 and 25.151 ms).

**Go condition:** the two sample sets do not overlap (L0 maximum < L1 minimum). It holds on this calibration, with 2.04 ms between them.

**Everything else in A9 is unchanged:**
- The pilot's live check, edge-sensing accuracy of at least 95% on the adaptive requests, remains the test of the threshold.
- A pilot no-go still needs a further amendment before any G5 data.

The threshold is written to [`configs/g5/g2v3_sensing.json`](../../configs/g5/g2v3_sensing.json) (the A9 template plus the threshold and its provenance).

## Disclosure

- **What informed the rule:** it was chosen after seeing the calibration samples. These are calibration probes, not G5 data or any latency outcome.
- **Why it is still predeclared for G5:** it is fixed before the pilot and the G5 run.
- **The record:** the A4 rule's value and the samples are kept with the G5 record.
