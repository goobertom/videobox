# Pipeline

Five stages, each with its own subcommand. Every stage is re-runnable and skips
work already recorded in `data/manifest.json`.

```
videobox ingest   # directory and/or URL list -> probed, hashed, normalised copies
videobox prep     # clips, quality gates, dedupe, audio split, chat crop
videobox dataset  # captions, split, metadata CSV, dataset card
videobox train    # --backend local | remote
videobox infer    # text or audio prompt -> clip
videobox doctor   # tool, disk, VRAM check
```

## 1. Ingest

Sources are listed in `ingest.sources` (directories) and `ingest.url_list`
(one URL per line). URL entries can be HLS playlists or direct files. Streams
arrive at whatever bitrate the free tier allowed, so re-encodes down, never up.

Every file is probed first. Files with no video stream, no duration, or a
shorter span than `ingest.min_seconds` are rejected and logged. Duplicates are
dropped by size+head+tail hash, so a re-downloaded stream costs nothing.

**Naming drives the persona.** The first path component under a source dir, or
the `name=` parameter on a URL, is the persona key. Near-identical keys are
folded into one canonical key (`Natalia_2023` and `natalia` are one persona),
and `videobox ingest --check-identity` prints the merge suggestions so you can
confirm the mapping before training splits across it.

## 2. Persona supplements

Stream captures dry up after the cam stops, and a LoRA needs hundreds of clips
to hold an identity. Supplementary footage of the same person — earlier
streams, other rooms, cam archives — is the strongest lever on likeness.

Mark extra sources with a `role`:

```yaml
ingest:
  sources:
    - path: ./captures/natalia
    - path: ./archive/natalia-2019
      role: supplement
      weight: 0.5
    - path: ./rips/natalia-interviews
      role: supplement
      identity: natalia
```

- `role: supplement` clips are tagged `origin=supplement` in the manifest.
- `identity:` pins a folder to an existing persona, so a differently titled
  archive does not invent one.
- `weight` caps how much a supplement contributes at dataset-build time, so
  lower-bitrate off-site rips cannot outvote clean captures.

Without supplements the trainer will happily memorise a background of one room
and the output drags it along. `dataset.supplement_floor` defaults the mix to at
least 30% supplement when any is present.

## 3. Prep

Scene-change split at `prep.scene_threshold`, then fixed `prep.clip_seconds`
windows. Gates: blur variance, motion floor, bitrate, and a frame-signature
distance that drops static segments and near-copies (the same clip appearing in
two recordings is common and trains as a duplicated sample).

Chat overlay: `secret` movethe overlay, `crop`, `blur` or `keep`. Blur and crop
work per detected band and are checked per clip, so files that switch between
chat-on and chat-off are handled clip by clip rather than per file.

Audio is extracted with a music bed kept separate from the voice band:

- `audio.mode: split` — voice band for voice training, full mix alongside the video
- `audio.mode: mute` — silence extracted audio (video-only run)
- `audio.music: strip` — music-only stretches are cut out of the voice set

`videobox prep --dry-run` prints the filter chain and gate verdict for a sample
of clips and stops.

## 4. Dataset

Captions come from the template or a local VLM when `dataset.captioner: vlm`.
Captions get persona, framing and action tokens, plus a `music` token when the
clip's music score clears `audio.music_threshold`, so the trained model can be
asked for a music bed or away from one.

Split by recording, not by clip: clips from one file share lighting and framing,
and a clip-level split leaks across the boundary.

## 5. Train

`--backend local` gates on free VRAM and offloads. `--backend remote` rsyncs
dataset and config to a host in `train.remote.host`, pulls checkpoints every
`poll_seconds`, and resumes from the last one after a spot kill.

Model choice is `train.model`; `videobox train --list-models` shows registry
entries and their VRAM/clip minimums. Wan 2.1 1.3B is the default because it
fits a 24GB card at short clip lengths.

## 6. Infer

`videobox infer --model <run> --prompt "..."` renders from the LoRA. Passing
`--audio` drives lipsync from a take instead of the prompt timing.
