# Running videobox on a PC

Linux, or Windows through WSL2 (CUDA works there; native Windows does not — the
ffmpeg and rsync paths assume POSIX). NVIDIA GPU with 12 GB+ VRAM for the 1.3B model
at 640px.

## Read this first

Three gaps are open (see `docs/consolidation.md`). Work around them; do not assume:

1. **URLs are not fetched yet.** `ingest` does not call `ingest/fetch.py`. Download
   your recordings yourself and use a `path:` source, not `urls:`.
2. **`music.py` is not called.** `music_gate` and `audio.music: strip` have no effect.
3. **`limits` are not enforced.** Watch disk yourself.

The steps below are ordered around that.

## 0. Check the machine

```sh
nvidia-smi                    # GPU visible and driver loaded?
df -h .                       # ~50 GB free per 10 h of footage, + checkpoints
```

12 GB VRAM is the floor for the default model. Below that, drop `resolution` to 512
and raise `grad_accum` before trying anything else.

## 1. Install

```sh
sudo apt install ffmpeg git python3-venv rsync
git clone <repo> videobox && cd videobox
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

## 2. Environment checks

```sh
python -m videobox.doctor      # ffmpeg, storage, GPU/VRAM, disk headroom
```

Every line should pass. A GPU or ffmpeg failure stops you here rather than an hour in.

## 3. Make a workdir

```sh
python -m videobox.sample --list
python -m videobox.sample --profile solo-cam --out ./work
cd work
```

This validates profile keys against `Config` and refuses to write a bad config. Start
with `solo-cam`; the other two add supplements and music on top.

`--out` never overwrites an existing `config.yaml`.

## 4. Put recordings in place

`urls:` is inert, so edit `config.yaml` to a directory source:

```yaml
ingest:
  sources:
    - identity: natalia
      role: primary
      weight: 1.0
      path: /absolute/path/to/recordings
```

`.mp4`/`.mkv`/`.ts` in that folder, longest and most representative first. Filenames
are ignored; `identity:` is what matters. The `urls.*.txt` files are still worth
keeping for when fetch lands.

## 5. Ingest

```sh
videobox ingest
```

Hashes for dedupe, probes, applies duration/resolution gates, normalises. Re-running
is a no-op on work already done.

## 6. Audit before you spend GPU time

```sh
videobox prep --dry-run
```

Writes nothing. Read the chat verdict per file: `crop`/`blur`/`mask`/`skip`. Tune
`chat.min_score` until it matches your eyes — chat panes must not end up in the
training frames and must not eat the frame either. Cheap CPU; the training run is not.

## 7. Cut clips

```sh
videobox prep
```

Scene-split, fixed-length cutting, sharpness/motion/bitrate filters, signature
dedupe, audio extraction.

## 8. Dataset

```sh
videobox dataset
```

Captions, train/val split, metadata CSV, dataset card. `min_clips` (400 in this
profile) aborts if yield is too low to be worth training on.

## 9. Train

```sh
videobox train --backend local
```

Expect the first run to fail: `models.yaml` command lines are guesses at the upstream
Wan entry points. Check the pinned Wan revision, fix the template in
`src/videobox/models.yaml`, then re-run. Checkpoints land in `runs/`.

## 10. Generate

```sh
videobox infer --prompt "she waves at the camera, smiling"
```

Verify `models.yaml` the same way before trusting the output.

## When something breaks

- ffmpeg not found → `python -m videobox.doctor`, or set `VIDEOBOX_FFMPEG_BIN`.
- OOM → lower `resolution`, raise `grad_accum`, keep `batch_size: 1`.
- VRAM below 12 GB → the `1.3B` model only; do not try `14B` locally.
- Chat pane in every frame → `chat: crop` in `config.yaml`, after checking step 6.
- Bad `config.yaml` keys → re-run step 3 into a fresh `--out`.
