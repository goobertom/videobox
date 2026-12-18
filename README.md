# videobox

Turn long screen-recorded stream captures into a training set, fine-tune a video model
on a specific performer, and generate clips from a text prompt.

Default base model: **Wan 2.1** (T2V-1.3B local, T2V/I2V-14B rented). The model layer is a
YAML registry, so LTX-Video, HunyuanVideo, CogVideoX and anything else you can put a
command line around are drop-in alternatives — see `src/videobox/models.yaml`.

No recorder. You bring files (or a list of `.m3u8` URLs) that you already have.

```
ingest  -> prep -> dataset -> train -> infer
                      \-> voice (clone from the same audio)
```

## Pipeline

| stage | what it does |
| --- | --- |
| `ingest` | walks a source dir or a URL list, probes, content-hashes and dedupes, normalises to constant fps/resolution, extracts audio |
| `prep` | scene-aware clipping, dead-air and title-card trim, blur/quality gate, duplicate rejection, chat overlay handling |
| `dataset` | captions clips, writes `metadata.csv` + splits + dataset card |
| `train` | runs a LoRA finetune on `local` or `remote` backend, resumes after interruption |
| `infer` | prompt -> clip with the trained LoRA |
| `voice` | audio slicing + voice-clone run |

**Chat overlays.** Some captures have the chat pane burnt in, some don't. `chat.mode: auto`
scores candidate bands (right/left column, top/bottom strip) for text edge density and
temporal variance and decides per file. `crop` (default) removes the band, `blur`/`mask`
cover it, `keep` leaves it, `off`/`absent` skip. Decision + geometry land in the manifest
and in `data/clips/report.csv` so you can audit them.

## Requirements

* `ffmpeg`/`ffprobe` on `PATH`
* Python 3.10+
* `pip install -r requirements.txt`

## Quick start

```bash
cp config.example.yaml config.yaml
export VIDEOBOX_FFMPEG_BIN=ffmpeg          # only needed if not on PATH

# 1. files you already have ...
videobox ingest --from-dir /mnt/captures
# ... or URLs, one per line, '#' for comments
videobox ingest --url-list urls.txt

# 2. inspect overlay decisions before cutting anything
videobox prep --dry-run

# 3. cut, filter, caption, split
videobox prep
videobox dataset

# 4. train
videobox train --backend local --model wan2.1-t2v-1.3b
videobox train --backend remote --model wan2.1-t2v-14b    # see docs/gpu.md

# 5. generate
videobox infer --prompt "she waves at the camera, bedroom, soft light"

# optional: voice
videobox voice prep && videobox voice train
```

Every stage is resumable and idempotent: work already recorded in the manifest is skipped.
Re-running after adding files picks up only the new ones.

## Compute

`--backend local` gates on detected VRAM and picks precision/offload accordingly.
`--backend remote` rsyncs the dataset and config to a host you already have, runs there,
and pulls checkpoints back on interrupt or completion. Credentials come from the
environment only:

```bash
export VIDEOBOX_REMOTE=user@host          # ssh destination or alias
export VIDEOBOX_REMOTE_DIR=/workspace/job
videobox train --backend remote
```

Local and remote share one config and one model spec, so a run can start on a spot pod and
be finished at home. Sizing and the "what actually fits" table: `docs/gpu.md`.

## Docs

* `docs/pipeline.md` — stage by stage, manifest schema, tuning knobs
* `docs/gpu.md` — VRAM table, spot-instance walkthrough, resume semantics
* `docs/legal.md` — what is safe to train on

## Status

Stage 1 scaffold: the capture-side plumbing, filtering, dataset writer, backend driver and
overlay heuristics are all real and runnable. The model specs in `models.yaml` shell out to
upstream finetune entry points — check them against the upstream repo version you pin.
