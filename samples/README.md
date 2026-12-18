# Sample models

Three ready-made profiles, so you don't have to invent a config to find out the
pipeline works. They are **configs plus expected dataset shapes** — no weights
are trained here. You bring the recordings and the GPU.

```sh
pip install -e .            # or: export PYTHONPATH=src
python -m videobox.sample --list
python -m videobox.sample --profile solo-cam --out ./work-solo
```

The scaffolder writes `work-*/config.yaml` (base config + profile overlay),
creates the dirs, copies the URL template, and prints the five commands. It
never touches an existing `config.yaml`.

## The three

| profile | what it proves | chats | music | backend |
|---|---|---|---|---|
| `solo-cam` | the pipeline runs end to end at all | none | kept | local |
| `multi-source` | identity merge, role weights, duplicate rejection | cropped | stripped | remote |
| `music-voice` | music gating and the voice-clone stage | blurred | stripped | remote |

Run them in that order. `solo-cam` first: if a one-file, no-chat, music-free
source misbehaves, the problem is the pipeline, not your content.

## Before you trust the numbers

The URLs in `samples/urls.*.txt` are **empty templates with the shape commented
in**, not live links. recordbate-style paths look like
`/api/download/<recording-id>` or `/embed/<model>/<recording-id>`, but the site
reshuffles them — confirm in a browser, then paste. Same for any other
recording host: `videobox ingest` only needs ffmpeg-readable URLs, so a direct
mp4 or m3u8 works fine.

The `expect:` fields (hours, clips) are what each profile assumes, not
measurements. `min_clips` in each profile is set below that so a thin source
still clears the gate; `limits.*` caps disk so a fat source can't fill it.

## Sizing reality

`multi-source` at 10 h assumes roughly 1800 clips after filtering — the plausible
target is **400–800**. Wall-clock on a rented 24 GB card is a few hours for
`multi-source`, and `music-voice` is the slow one because the voice stage wants
clean isolated speech. Personal use only; see `docs/legal.md`.
