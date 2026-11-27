---
id: T-20261126-06
date: 2026-11-26
status: parked
trigger: the accept loop lands and the MTP path is measured end to end
areas: [spec-decode, ornith]
question: Does a block-diffusion drafter beat the MTP head on agentic coding, and what does its verify cost?
---

# DFlash as the second draft type (`--spec-type draft-dflash`)

`ornith-ai/Ornith-1.5-35B-A3B-DFlash` is 0.772 GB BF16, arch `DFlashDraftModel`: 6 layers, hidden 2048, 32 q /
8 kv heads, head_dim 128, intermediate 6144, **dense** MLP, 5 layers at sliding window 4096 plus 1 full. It proposes
a **block of 16** tokens in one parallel pass, conditioned on hidden states from target layers
`[1, 6, 11, 16, 22, 27, 32, 37]` (mask token 248077). KV at 262144 is about 325 MB.

So it is a different trade from MTP: sixteen proposals per pass against one, at a cost of a 16-token verify step
whose expert traffic rises from 19.8 unique experts of 32 (n=4) toward 28-30 (n=16), i.e. ~3.5x a single token.

The owner's concern is the right one: acceptance on agentic coding may be worse than MTP's 0.85-0.88. Measure both
on the same code prompts before choosing. Plan: implement as a second drafter behind the same accept loop, keep
MTP the default until numbers say otherwise, and consider selecting by content at run time.

Needs the eight layer taps available in serving, not just through the measurement dump.

## Inventory verified against the downloaded checkpoint (2026-11-27)

`hf download ornith-ai/Ornith-1.5-35B-A3B-DFlash` is done on supra:
`/DATA/llm/huggingface/hub/models--ornith-ai--Ornith-1.5-35B-A3B-DFlash/snapshots/942d20fee84d04c9ecbf18e9c6fc4144914a1d5d`
(1 file, 771,819,680 B).

69 tensors, all BF16, 771,812,352 B of tensor data:

| group | count | shapes |
|---|---|---|
| `fc.weight` | 1 | [2048, 16384] — eight target-layer taps x 2048 |
| `hidden_norm.weight`, `norm.weight` | 2 | [2048] each |
| per layer x 6 | 11 each | `input_layernorm` and `post_attention_layernorm` [2048]; `q_proj` [4096,2048], `k_proj`/`v_proj` [1024,2048], `o_proj` [2048,4096]; `q_norm`/`k_norm` [128]; `mlp.{gate,up}_proj` [6144,2048], `mlp.down_proj` [2048,6144] |

No embedding table and no `lm_head`: both are borrowed from the trunk, which matches the MTP drafter's arrangement.
There is no separate `fc` input for the embedding, so the draft token's embedding enters downstream of `fc`, not
through it — the module has to place it, and the FP64 reference in the test is what settles where.

**The publisher's own serving recipes use block size 8, not the config's 16**: `num_speculative_tokens 8` for
vLLM and `--speculative-dflash-block-size 8` for SGLang. Start at 8 and measure 4 and 16 against it.
