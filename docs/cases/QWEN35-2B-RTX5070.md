# Qwen3.5-2B on RTX 5070 Laptop: 4K decode from 32.8 to 68.4 tok/s

Generation on Qwen3.5-2B reached 68.4 tok/s at 4096 prompt tokens and 62.7 tok/s
at 8192, up from 32.8 tok/s at 4096 on the same engine's eager decode path. The
engine runs in bfloat16 on an NVIDIA GeForce RTX 5070 Laptop GPU with 8 GB of
memory, under WSL2. The gains come from the decode path: CUDA-graph replay of the
per-token step, an explicit grouped-query attention path, a fused kernel for the
Gated DeltaNet recurrence, fused normalization, and a split-K flash decode for
the full-attention layers.

- **Engine source**: [`enginetailor/models/qwen35/`](../../enginetailor/models/qwen35/)
- **Measurement harness**: [`enginetailor/models/qwen35/bench_ollama_std.py`](../../enginetailor/models/qwen35/bench_ollama_std.py)
- **Acceptance gate**: [`enginetailor/models/qwen35/gate.py`](../../enginetailor/models/qwen35/gate.py)
- **Peer harness**: [`scripts/measure_sglang.py`](../../scripts/measure_sglang.py)

## Setup and acceptance contract

- **Workload.** Batch 1, greedy, prompt depth 4096 or 8192 tokens, 128 generated tokens, a fresh KV cache per trial.
- **Weights.** `Qwen/Qwen3.5-2B`, bfloat16.
- **Timing standard.** Ollama's official counters, so both arms report one metric. `prompt_tps = prompt_eval_count / prompt_eval_duration` and `gen_tps = eval_count / eval_duration`. Each cell reports the median of retained trials after one discarded warmup.
- **Cache hygiene.** Every warmup and trial packs its prompt with a unique salt, so no trial reuses a cached prefix and inflates its prefill rate.
- **Correctness bar.** `python -m enginetailor.models.qwen35.gate 128` reports 127 of 128 top-1 agreement, and `--negative-control` convicts a broken decode.
- **Baseline.** The same engine's eager decode path, 32.8 tok/s at 4096 and 28.8 tok/s at 8192.
- **Peer.** SGLang 0.5.15 at `dtype=bfloat16` with no quantization, on the same box in the same session.

## What the decode path changed

| Stage | Change | gen@4096 (tok/s) |
|---|---|---:|
| Eager baseline | decode issued per token from Python | 32.8 |
| CUDA-graph decode | capture the decode step once, then replay it | 56.0 |
| Explicit grouped-query attention | `head_dim=256` has no fused SDPA path | 61.7 |
| Fused GDN recurrence | one kernel per token advances the recurrent state | 62.8 |
| FlashInfer RMSNorm | replaces the elementwise normalization chain | 67.1 |
| Fused gated RMSNorm | one kernel per Gated DeltaNet layer | 67.7 |
| Split-K flash decode | streams the bfloat16 KV buffer once | 71.5 |
| In-graph argmax | greedy feedback stays on device | 71.6 |

These milestones are medians from different sessions, so their local gains do not
sum, and each stage is comparable only to the stage above it.

## Same-session measurement, 2026-08-02

Ten retained samples per cell after one discarded warmup, in AB then BA order.

| Arm | Depth | gen tok/s | ms/tok | CV |
|---|---:|---:|---:|---:|
| enginetailor, bfloat16, graph decode | 4096 | **68.4** | 14.62 | 0.044 |
| enginetailor, bfloat16, graph decode | 8192 | **62.7** | 15.95 | 0.017 |
| SGLang, bfloat16 | 4096 | 57.42 | 17.42 | 0.047 |
| SGLang, bfloat16 | 8192 | 35.77 | 27.95 | 0.614 |

The 8192 SGLang arm is not a valid comparator. Its second order block fell from
58.09 to 14.93 tok/s, a coefficient of variation of 0.614. The session withdrew
that peer row and kept the enginetailor numbers self-relative to their own
baseline. The same session also measured below an earlier 4096 median of
74.9 tok/s, so read the 2.09x here as a gain against the eager baseline rather
than as a margin over SGLang.

## Reproduce

Engine arm, bfloat16 body with CUDA-graph decode:

```bash
python -m enginetailor.models.qwen35.bench_ollama_std \
  --engine enginetailor --enginetailor-engine graph \
  --depths 4096,8192 --n-gen 128 --repeats 3 --warmup 1
```

Correctness gate:

```bash
python -m enginetailor.models.qwen35.gate 128
python -m enginetailor.models.qwen35.gate 128 --negative-control
```

Peer arm, SGLang 0.5.15 in bfloat16 with no quantization:

```bash
python scripts/measure_sglang.py --model Qwen/Qwen3.5-2B --dtype bfloat16 \
  --mem-fraction-static 0.85 --input-len 4096 --output-len 128 --batch 1
```

`bench_ollama_std.py` also drives the Ollama peer with `--engine ollama`, so both
arms report the same counters. Keep `--allow-cpu` for debugging only, since CPU
results are not comparable to GPU results.
