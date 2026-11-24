# Correctness criteria: heterogeneous-GPU correctness (`heterogeneous-v3`)

How output equivalence is judged across configurations when the edge and the cloud run different GPUs. The protocol ID is `heterogeneous-v3` ([heterogeneous_correctness.py](../../src/adaptive_vlm/benchmark/heterogeneous_correctness.py), [reference.py](../../src/adaptive_vlm/campaign/reference.py)); a campaign grid selects it with `"correctness_protocol": "heterogeneous-v3"`.

## Why per-GPU references

Different GPU generations pick different attention kernels and accumulate in different orders, so the same BF16 model can produce different tokens for the same request on two GPUs. PyTorch documents this: attention implementations can give different floating-point results, and reproducibility is not guaranteed across platforms ([SDPA](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.scaled_dot_product_attention.html), [reproducibility](https://docs.pytorch.org/docs/2.7/notes/randomness.html)).

The criterion therefore separates two questions:

1. **Implementation and transport correctness**, which must be exact: on one GPU, the decomposed and split paths must give bit-identical results to the pinned monolithic model, and the wire must deliver the tensor unchanged.
2. **Agreement between GPUs**, which is reported, not required: a token difference between the edge GPU and the cloud GPU is a property of the hardware pair, not a defect.

Native inference stays unchanged: pinned BF16 weights, Pillow preprocessing, greedy decoding, a 32-token budget. No quantization, forced math attention or FP32 runtime is adopted to make GPUs agree.

## Required evidence

A campaign launches only when the reference bundle verifies (`verify_reference_evidence`) for its manifest:

1. **Identical inputs.** The bundle binds the model artifact and contract, the frozen manifest and image hashes, the prompt and generation settings, the pinned model source and the runtime package versions. Relocated inputs must have identical semantic request content, excluding filesystem paths.
2. **Exact same-device equivalence over the whole manifest.** On each GPU, every request runs through the pinned monolithic path and the decomposed path, with bit-identical projected tensors, output token IDs and text. Both reports and their per-request journals are bound by SHA-256, together with the hashes of the tested model implementation (`implementation_hashes`).
3. **Exact transport invariants.** Bounded framing, payload checksums, exact BF16 serialization, client/server request-byte equality, the expected projected payload size and total byte accounting. No tolerance is introduced for transport errors.
4. **Per-configuration references.** Each configuration's outputs must equal the reference for its own arithmetic:
   - `edge/full`: the edge GPU's same-device reference;
   - `cloud/raw_image`: the cloud GPU's same-device reference;
   - the lossless splits: a distributed control run over the full manifest (1 warm-up, 3 repetitions) on the edge/cloud pair;
   - each lossy configuration: its own control run (for int8, quantize then dequantize; 1 warm-up, 3 repetitions), which must be repeatable.
5. **Within-configuration repeatability.** Successful repetitions of a request produce identical tokens and text within a configuration and match its control. Failed attempts stay recorded and count toward failure rates; they are never retried into successes.
6. **Full discrepancy reporting.** Cross-GPU token agreement, the differing request IDs, decoded outputs, token lengths and quality scores are reported alongside the latency data.

A row that disagrees with its reference fails correctness. Quality across configurations is compared with the official VQA evaluator on the same request IDs (G2 v3 protocol section 9).
