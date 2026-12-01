# G2 v3 lossless transport (24 November 2026)

**Gate L1: lossless part passed; the warm-versus-cold check at 20 ms RTT is deferred** to the integration rehearsal or, at the latest, the AWS pair before the pilot ([amendment A1](../../docs/protocols/g2-v3-protocol.md#a1-warm-up-policy-n7-threshold-and-the-l1-transfer-check-24-november-2026-phase-3-before-any-g2-v3-measurement)). Nothing here was measured on a campaign host. The codec times come from the development host and are measured again in the pilot on AWS.

## What this step added

| Piece | Where |
| --- | --- |
| Protocol version 2: many frames per connection, `WARMUP_REQUEST`/`WARMUP_RESPONSE`, a `codec` field on tensor requests | [protocol.py](../../src/adaptive_vlm/transport/protocol.py) |
| Server: one thread per version 2 connection (at most 16), model requests serialised by one lock, health and warm-up answered without waiting for the model; version 1 unchanged | [server.py](../../src/adaptive_vlm/transport/server.py) |
| Client: `ConnectionPool` with persistent connections, a 1 MiB warm-up transfer per new connection, `TCP_NODELAY`, no silent retries, and per-request reuse and TCP state (congestion window, slow-start threshold, smoothed RTT, RTO) | [client.py](../../src/adaptive_vlm/transport/client.py) |
| Cloud and split policies use the pool under version 2 and report `network_connection_reused`; version 1 rows keep the pilot's metric set | [execution/](../../src/adaptive_vlm/execution/) |
| Lossless codec `bf16-planes-zstd-v1` (byte-plane split + zstd) and its registry; split payload format `bf16_zstd` | [transport/codecs/](../../src/adaptive_vlm/transport/codecs/) |

The configuration-space entry `distributed/projected/bf16_zstd` and its quality metadata belong to the configuration-space step. Faster edge vision through CUDA graphs or `torch.compile` was optional and was not attempted.

## Lossless codec on the pilot's tensors

```bash
.venv-model/bin/python scripts/analysis/codec_ratio.py --output results/g2v3-transport-20261124/codec_ratio.json
```

Each of the pilot's 120 short-task images went through the pinned vision encoder and projector on the development host's GPU. Each tensor was coded and decoded five times; the record keeps the median of the five. [codec_ratio.json](codec_ratio.json) holds every request.

| | Value |
| --- | --- |
| Round trip | Bit-exact on all 120 tensors |
| bf16 tensor | 2,985,984 bytes |
| Coded (zstd level 3) | median 2,122,614 bytes (2,117,766–2,128,514); ratio 0.711 (0.709–0.713) |
| int8 tensor, for comparison | 1,494,450 bytes |
| Encode / decode | median 9.5 ms (8.8–21.7) / 2.7 ms (2.5–4.3), development-host CPU |
| N7 threshold | 863,370 bytes saved × 8 / 12.3 ms ≈ **564 Mb/s**: `bf16_zstd` is predicted to beat the bf16 split below it |

Because the round trip is bit-exact, the cloud receives the same tensor as with the bf16 payload. The end-to-end test (`tests/execution/test_persistent_policies.py`) checks this through the server too. A lossless configuration therefore produces the same tokens as the bf16 split: the first L1 condition.

The codec saves about 0.86 MB per request. At 100 Mb/s that is about 69 ms of transfer for 12 ms of coding; at 1 Gb/s it is 7 ms against 12 ms, a loss. The lossless split scenario WS1 runs at 500 Mb/s and above, close to the threshold, so the codec barely changes its margin there.

## Warm versus cold transfers (functional check only)

```bash
.venv/bin/python scripts/network/warm_transfer_check.py --transfers 20 --output transfer_loopback_idle0.json
.venv/bin/python scripts/network/warm_transfer_check.py --transfers 20 --idle-ms 500 --output transfer_loopback_idle500.json
```

On unshaped loopback (no added RTT) a 2,986,476-byte transfer took a median of 5.9 ms cold and 5.7 ms warm, with idle gaps of 0 ms; with 500 ms gaps, 7.0 ms and 6.4 ms. These runs check the code path, not the gate: on loopback the RTT is far below a millisecond, so slow start barely costs anything.

They also show why amendment A1 sets `tcp_slow_start_after_idle = 0`. The congestion window read before each warm transfer kept growing even with 500 ms gaps (16 to 34 segments), although the default setting of 1 restarts slow start after an idle period. The kernel applies that restart at the moment it sends, after the reading. A window reading before a request therefore cannot prove a connection is warm, so the setting itself must be checked at preflight.

## Files

| File | Content |
| --- | --- |
| [codec_ratio.json](codec_ratio.json) | Per-request coded size, ratio, encode and decode time, int8 size and tensor hash |
| [transfer_loopback_idle0.json](transfer_loopback_idle0.json), [transfer_loopback_idle500.json](transfer_loopback_idle500.json) | Loopback transfer checks |
| [SHA256SUMS](SHA256SUMS) | Checksums |
