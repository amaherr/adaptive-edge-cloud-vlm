# G2 v3 integration rehearsal (phase 7, 25 November 2026)

**Gate R1 passed.** A mixed loopback rehearsal with every configuration, codec and load generator completed with **0 correctness mismatches**, every sub-block valid, and no load process left running. Amendment A5 of the [protocol](../../docs/protocols/g2-v3-protocol.md) declares the design. This is an engineering check on the development host, unshaped, with the fake model; it is never reported as a testbed.

## How it was made

```bash
.venv-model/bin/python scripts/campaign/rehearse_g2v3.py --fresh
```

- **What ran:** the real campaign supervisor on [g2v3_loopback_rehearsal.json](../../configs/campaigns/g2v3_loopback_rehearsal.json) and [rehearsal_grid_g2v3.json](../../configs/profiles/rehearsal_grid_g2v3.json):
  - the fake model behind a protocol-version-2 `adaptive-server`;
  - all five configurations;
  - real load processes on the CPU: the edge load, C2, C3 with two workers, and two tenants;
  - 10 sub-blocks and 215 measured attempts, short and long tasks.
- **Reference:** one unloaded interleaved run of each task's whole manifest against the same server, after the campaign. Every campaign row is compared with it under the campaign's correctness rules.

## Faults and what the system did

| Fault | Outcome |
| --- | --- |
| Supervisor hard-killed (SIGKILL) during the first sub-block | Its children exited with it; the restarted supervisor resumed the sub-block with no gap or duplicate row |
| One of two tenants killed during the Q sub-block | The tenant gate invalidated it: "tenants not all alive in 23 responses"; it was moved to `invalid/` and rerun valid |
| One of two C3 workers killed during the C3 sub-block | The cloud gate invalidated it: "cloud load C3 not alive in 23 responses"; it was rerun valid |

The protocol-level faults are tests in [test_g2v3_faults.py](../../tests/transport/test_g2v3_faults.py):
- **Connection dropped mid-tensor**, from the client or from the server: one attempt fails, and the server keeps serving.
- **Unknown codec and codec mismatch:** the server refuses the request and stays up.
- **Stale cloud sensing:** the decision is marked `stale_state`.

## Two engineering fixes found by the rehearsal

- **CPU contention:** on the CPU, torch spread every load operation over all 16 cores. With C3's two workers busy, the edge-load worker could not start within its 60 s limit. The worker now uses one thread on the CPU, and the rehearsal's C2 and C3 levels run at 25% duty.
- **A reference for every request:** the first comparison used the unloaded sub-blocks as references, but the long task's training IDs run only under L1, so they had none (15 apparent mismatches). The reference is now a separate unloaded run of every manifest, as the campaign's same-device reference is built.

## Not covered here

- **Shaping:** `tc netem` needs a password on this host. The warm-versus-cold transfer check of gate L1 (amendment A1 rule 4) runs on the AWS pair before the phase 8 pilot.
- **Real-model correctness:** the same-device references and their check run with the pinned model on the campaign hosts (phase 8 preflight).

## Files

| File | Content |
| --- | --- |
| [report.json](report.json) | Fault steps, campaign status, per-sub-block journal checks, the correctness comparison and the gate |
| [SHA256SUMS](SHA256SUMS) | Checksums |
