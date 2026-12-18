# pipeline reference

Stage order, inputs, outputs and the knobs that matter.

## 0. Sources

Either a directory of files (`ingest --from-dir`) or a URL list (`ingest --url-list`), one
`.m3u8`/direct URL per line, `#` for comments. URL fetches use ffmpeg stream copy with
reconnect and retries; partial downloads are `.part` until they complete.

## 1. `ingest`

Per file: content hash -> gate -> normalise -> chat decision.

* Hash is size + first 4 MiB + last 4 MiB. Cheap on 8 GB captures, catches re-downloads.
* Gates: `min_height` (default 480 — free-tier captures bottom out here), `max_height`,
  `min_duration_s` (default 600 so stray clips don't get in), and a required audio track.
* Normalisation: constant fps, height capped, `cropdetect` to note letterboxing,
  near-lossless x264 CRF 16. Intermediates are deleted after clipping.
* Chat decision runs on the *normalised* file and is written into the manifest.

### Manifest

`data/manifest.jsonl`, append-only. Records are `{stage, kind, hash, path, ...}` with
`kind` in `source | reject | normalized | clip | audio`. Re-running any stage skips work
already recorded, so ingest is safe to interrupt and resume.

### Chat handling

`chat.mode`:

| value | behaviour |
| --- | --- |
| `auto` | score right/left column and top/bottom bands, decide per file |
| `present` | trust `chat.region`, skip detection |
| `absent` | never crop, useful for a clean-only source set |
| `off` | skip detection entirely |

Scoring uses text edge density, temporal variance in the band, and how much of the file's
total activity is confined to it. Threshold is `chat.min_score`.

`chat.action` applies to detected regions: `crop` (default, removes it), `blur`, `mask`
(solid box), `keep`. Regions are in source pixels, `chat.pad` grows the band.

Always run `videobox prep --dry-run` after ingest. It prints every decision; audit lands in
`data/clips/report.csv`. Get this wrong and you train on chat text.

## 2. `prep`

Scene-detect (`prep.scene_threshold`), split on cuts, chunk runs longer than
`max_clip_seconds` into `clip_seconds`.

Each candidate clip is re-checked on *its own* frames: sharpness (Laplacian variance),
brightness bounds, motion floor when `drop_static`, bitrate floor, and an 8x8 spatial
signature compared against every clip already accepted (`prep.dedupe.min_distance`).

Chat filter, scale to `target_height`, even-dimension crop, audio extraction to
`data/audio/<clip>.wav`. Nothing is trained on a file that failed a gate.

## 3. `dataset`

Captions per clip, then a seeded shuffle and split.

* `captioner: template` — deterministic framing/motion/setting phrasing. Works offline and
  immediately; captions are generic.
* `captioner: vlm` — sampled frames to a local vision model. Slower, much better.
* `blend_chat_subtitles` — when a clip still shows chat, the caption says so.

Output: `data/dataset/metadata.csv` (`file_name,prompt,...`), `val.csv`, `clips/`, and a
dataset card. Nothing here invents data: if a clip is bad, fix the gate and re-run.

## 4. `train`

Choice of backend, no code change:

```bash
videobox train --backend local  --model wan2.1-t2v-1.3b
videobox train --backend remote --model wan2.1-t2v-14b
```

Preflight blocks on: missing metadata, `prep.clip_seconds` longer than the model's window,
missing remote settings, no remote GPU. It warns (does not block) under `MIN_CLIPS` clips,
under-VRAM hosts, and empty captions.

Outputs land in `runs/<model>/output`, logs in `runs/<model>/train.log`. Only
`train.keep_checkpoints` are retained; pruning happens after each run.

## 5. `infer`

Picks the newest LoRA in the run directory and generates `out/<timestamp>.mp4`.
`--audio take.wav` muxes your own track in for lipsync; `videobox voice speak --text ...`
produces one.

## Failure modes worth knowing

* **Everything rejected as "static"** — capture of a mostly idle room. Lower
  `prep.min_motion` or raise `min_sharpness` tolerance.
* **Chat still visible in clips** — detection missed it. Set `chat.region` by hand and
  `chat.mode: present`.
* **Clips are all one framing** — you probably ingested a single long static session. Mix
  several recordings before training.
