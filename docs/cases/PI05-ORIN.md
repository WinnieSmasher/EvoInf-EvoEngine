# Pi0.5 on Jetson AGX Orin: action latency from 866.2 to 190.3 ms

Pi0.5 turns three camera views into a 50x32 action chunk in ten flow-matching
steps. On a Jetson AGX Orin Developer Kit in strict bfloat16, the accepted engine
tip measures 190.3 ms per cold action request against 866.2 ms at bring-up. The
only head-to-head measurement against an independently built Pi0.5 engine, PhyAI,
is a same-session board at 313.27 ms against 333.88 ms.

- **Engine source**: [`enginetailor/models/pi05/`](../../enginetailor/models/pi05/)
- **Measurement harness**: [`bench.py`](../../enginetailor/models/pi05/bench.py)
- **Acceptance gate**: [`gate.py`](../../enginetailor/models/pi05/gate.py)

## Setup and acceptance contract

- **Workload.** Batch 1, three camera views, ten flow-matching steps, one 50x32 action chunk, strict bfloat16 with quantization disabled.
- **Prefix width.** A dense language prefix of M=968, which is 768 image tokens plus 200 padded language tokens, 138 of them real.
- **Timing.** A CUDA Event around the model step only, warmup 3, timed 5, median reported with the raw repetitions.
- **Correctness bar.** `python -m enginetailor.models.pi05.gate 10` plus a negative control that must convict.
- **Hardware.** Jetson AGX Orin Developer Kit at sm_87, nvpmodel MAXN, an exclusive GPU lock held for the whole run.

## Latency

| Board | Latency | Compared with | Protocol |
|---|---:|---|---|
| Same-session head-to-head | **313.27 ms** | PhyAI 333.88 ms | CUDA Event, warmup 3, timed 5, dense M=968 on both sides |
| Accepted engine tip | **190.3 ms** | bring-up 866.2 ms | same workload, later engine state |

The head-to-head board is the only same-session comparison. There the engine is
1.066 times faster than PhyAI. The 190.3 ms tip is a later engine state measured
without a same-day PhyAI run, so reading it against the July PhyAI latency gives
1.75 times, while reading it against the engine's own bring-up gives 4.55 times.
Any claim about PhyAI should use the head-to-head board.

The same board has since been measured at 193.0 ms on its last strict-bfloat16
runs. The archive records 190.3 ms as the accepted tip. The two sit inside the
spread this board shows across sessions.

## Where the gain came from

Replaying the ten-step denoise loop in one captured CUDA graph is the largest
single lever, because the eager loop is launch bound rather than compute bound.
The useful levers after that are the compiled language prefix and action stage, a
large-K bfloat16 down projection that beats the library fallback at this shape,
SDPA in place of the eager attention, a precomputed AdaRMS modulation table, and
reuse of the per-call orchestration plus residual and KV glue fusion. Those are
arithmetic and scheduling changes at unchanged bfloat16 precision.

## Reproduce

```bash
# engine latency, ten flow steps
python -m enginetailor.models.pi05.bench 10

# correctness gate
python -m enginetailor.models.pi05.gate 10
python -m enginetailor.models.pi05.gate 10 --negative-control
```

Two notes for the reader. The recorded board timed the step with CUDA Events,
while `bench.py` wraps the same step in a wall clock around
`torch.cuda.synchronize()`. The recorded run measured both timers on one arm at
315.64 ms and 316.00 ms, a 0.4 ms difference. The PhyAI comparator is a separate
engine with its own runtime and is not part of this release, so the peer arm
cannot be rerun here. Its alignment rule was to pin PhyAI's language width to 200,
which forced both sides to prefill the same dense M=968.

A latency from one board is a statement about that board. Do not rank it against
numbers measured elsewhere.
