# compute

## What the models actually want

| model | VRAM | notes |
| --- | --- | --- |
| `ltx-video` | ~12 GB | fast, low VRAM, good smoke test |
| `wan2.1-t2v-1.3b` | ~16 GB | default; the only Wan that fits a normal card |
| `wan2.1-t2v-14b` | ~48 GB | multi-GPU / FSDP |
| `wan2.1-i2v-14b` | ~48 GB | identity-locked, best for a specific face |
| `hunyuanvideo` | ~60 GB | slowest, highest quality |

VRAM numbers are for LoRA at `rank 32` on short clips with bf16. Full finetune needs
roughly double. `videobox models` prints the same table.

## Local

```bash
videobox train --backend local --model wan2.1-t2v-1.3b
```

The backend reads total VRAM via `nvidia-smi` and:

* switches to `fp16` on MPS (bf16 is emulated there),
* forces sequential offload when VRAM is short and `train.offload: auto`,
* warns but continues on CPU.

Practical local settings when you are under-VRAM: `clip_seconds: 4`, `target_height: 480`,
`grad_accum: 8`, `rank: 16`. Slower but it converges.

## Rented

You provision the box; videobox does not manage instances.

```bash
export VIDEOBOX_REMOTE=user@203.0.113.10      # or an ~/.ssh/config alias
export VIDEOBOX_REMOTE_DIR=/workspace/job
videobox train --backend remote --model wan2.1-t2v-14b
```

What it does: rsyncs `data/dataset` up, runs the spec command under `.preflight` guards
(remote `nvidia-smi` check), pulls `output/` back every 2 minutes and on exit.

* `--resume` is appended automatically when the local output directory already holds
  checkpoints, so a spot kill costs at most one interval of work.
* Host and directory stay in the environment; nothing credentialed is committed.
* `BatchMode=yes` is forced, so key-based auth must already work non-interactively.

Provider notes: 1.3B/`ltx-video` fit a single 24 GB card; 14B wants an 8x48 GB node for
`--num_processes 8`. Spot pricing is fine given resume, but pick a region that keeps the
dataset rsync under a couple of minutes.

## Disk

| artefact | per hour of capture | notes |
| --- | --- | --- |
| source | 1–3 GB | free-tier bitrate, deleted with `ingest --cleanup` |
| normalised | 1–2 GB | near-lossless intermediate |
| clips | 0.3–0.6 GB | what actually trains, keep these |
| audio | 0.11 GB | 16 kHz mono wav |

Ten hours of source is a few tens of GB with intermediates. Run `videobox ingest --cleanup`
between batches rather than keeping sources.

## Honest expectations

* 20 clips gives a recognisable LoRA. A few hundred from varied sessions is where it starts
  holding identity.
* A single long recording produces a single framing; the model learns the room, not the
  person.
* LoRA cannot invent detail the captures never had. If the source is 720p blurred, output
  is soft.
