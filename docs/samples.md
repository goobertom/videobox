# Samples

How the three profiles relate to the real pipeline, and what to fix first when
they don't behave.

## What a profile is

A profile is a small YAML overlay. `overlay:` is merged onto
`config.example.yaml` — dicts merge, lists and scalars replace — so a profile
only states what differs from the default. Everything else stays default and
stays reviewable.

Keys a profile may set:

- `ingest.sources[]` — `identity`, `role: primary|supplement`, `weight`, and
  either `urls:` (a file) or `path:` (a directory)
- `prep` — clip length, chat action, `music_gate`, `dedupe_distance`
- `audio` — `mode`, `music`
- `dataset` — captioner, `min_clips`, `supplement_floor`, `music_tokens`
- `train` — backend, model, rank, steps, resolution, batch, grad accum
- `voice`, `limits`

## Fix order when something breaks

1. `videobox doctor` — ffmpeg, ffprobe, disk, GPU.
2. `videobox ingest` — did the URLs resolve to anything playable? A 200 with an
   HTML body is the common failure; ingest records it and moves on.
3. `videobox prep --dry-run` — read the chat and music verdicts. Wrong chat band
   means `chat:` or the band candidates in `chat.py` need widening.
4. `videobox dataset` — clip count against `min_clips`. Way under means the
   quality/motion gates are eating real content, not junk.
5. `train` — last. If the dataset card looks thin, more steps won't fix it.

## Expected weaknesses

- **`music_gate`** is per-profile on purpose, but the value is still untuned
  globally. `music-voice` sets 0.35 to bias toward stripping. A quiet room
  recording under that gate loses clean speech, which is worse than keeping a
  little music — prefer stripping over muting, and check the voice set has
  samples left.
- **`dedupe_distance` 0.04** in `multi-source` is tighter than default. If
  supplements are re-uploads at different quality, raise it; if two different
  poses vanish, lower it.
- **Voice clone off 6 s clips** is marginal. Expect to run `music-voice` a
  second time with `clip_seconds: 12` for the voice set only.

## Cleanup

`work-*` dirs are disposable and gitignored. Delete the whole dir to reset;
there is nothing worth keeping except `config.yaml` if you tuned it.
