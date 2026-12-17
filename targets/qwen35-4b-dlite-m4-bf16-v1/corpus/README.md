# Long-context corpus

The ten long-context cases in `workload.json` use 18 documents totaling 318,535 bytes
and one system document. [The source manifest](sources.json) pins the paths, byte counts
and SHA-256 digests. The prompts in the workload are already tokenized.

## Rebuilding the corpus

Use a full clone of the main branch. From the repository root, stage the documents in a
temporary directory. The initial release contains the pinned versions of 17 documents.
[ARCHITECTURE.txt](ARCHITECTURE.txt) and [METRIC-CONTRACT.txt](METRIC-CONTRACT.txt)
supply the two earlier versions used for measurement. Keep their original paths in the
staging directory so the input to `prepare` stays identical.

```bash
target=targets/qwen35-4b-dlite-m4-bf16-v1
release=$(git rev-list --first-parent --max-parents=0 HEAD)
stage=$(mktemp -d)
git archive "$release" docs "$target/corpus" | tar -x -C "$stage"
for doc in ARCHITECTURE METRIC-CONTRACT; do
    cp "$stage/$target/corpus/$doc.txt" "$stage/docs/$doc.md"
done
```

Run the external `mlx_baselines` preparation tool from the staging directory. Set
`PLAN`, `SNAPSHOTS`, `WORKERS` and `OUTPUT` to absolute paths for the sweep plan,
local snapshot manifest, worker configuration and output directory.

```bash
(
    cd "$stage" || exit 1
    python -m mlx_baselines.context_sweep prepare \
        --plan "$PLAN" --local "$SNAPSHOTS" --workers "$WORKERS" \
        --sources "$target/corpus/sources.json" --output "$OUTPUT"
)
```

`prepare` verifies each entry's `sha256` and stops on a mismatch, so a document that moves
fails the rebuild instead of quietly changing the corpus. Concatenated the way `prepare`
does it, the corpus is 294,751 characters, and `prepare` records it as
`corpus_sha256 bb0d662b3ad66ebd3ad99f788433ccfa3b6d88f8826ef1f6c327e22900cc15a8`, the
digest of the concatenation's canonical JSON encoding. Over the raw UTF-8 bytes the same
text is `6cefb6185f26666b5231add7fb4a0940cd37766c3eb78375274448be008762c4`.

It reaches every case. Measured against the pinned tokenizer, the largest slice any case
asks for is 133,629 characters for `documents-32768` and 127,220 for `agent-32768`, both
well inside 294,751.

## The system document

`sources.json:system` becomes the system message of every agent case. It is
`docs/MEASUREMENT-QUEUE.md` at 6,522 bytes, and it sets the fixed overhead of an
agent case to 2,034 tokens, measured. The 4,096-token agent case carries 0.15 of the timing
weight, so that overhead is a real budget: the document the corpus replaced was 6,497 bytes,
and this one is within 0.4 % of it, which keeps the budget the agent cases were frozen and
calibrated with. A longer document would work, but only by eating corpus text out of the
smallest weighted case.

## `practical_cases.py`

The agent cases are a multi-turn expense-summary task, and `context_sweep.prepare` reads
its two input files from this module's `CASES["expenses"]["inputs"]`. The file is parsed
with `ast.parse`, so the literal has to stay a module-level `CASES` assignment. The
records are synthetic; they carry no real ledger, no host path and no personal data.
