# Sample profiles

Three setups, easiest first. Each is a **full `config.yaml`**, not a patch on top of
one, and each is checked against `Config` before it is written — a key this build does
not know about stops the scaffolder instead of failing silently mid-run.

```sh
pip install -e .            # or: export PYTHONPATH=src
python -m videobox.sample --list
python -m videobox.sample --profile solo-cam --out ./work-solo
```

Then fill in the copied `urls.*.txt` (one link per line), run `videobox doctor`, and
walk ingest → prep → dataset → train.

| profile | what it exercises |
|---|---|
| `solo-cam` | baseline: one file, no chat, no supplements |
| `multi-source` | identity merge, role/weight on a supplement folder, dedupe |
| `music-voice` | music detection, music-only stretch stripping, voice clone |

Run them in that order. `solo-cam` should produce usable clips before you trust either
of the others.

## What is verified and what is not

Verified by the scaffolder: the config loads, and no key is unknown to `Config`.

Not verified, because it needs your files and a GPU: clip and hour yields, the
`chat.min_score` and `music_gate` thresholds, and the `models.yaml` command lines.

`expect.clips` numbers are rough post-filter guesses. Treat a run that lands far below
them as a signal to check thresholds, not as a hard failure.
