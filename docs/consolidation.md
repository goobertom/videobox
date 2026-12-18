# Open gaps after the merge repair

Recorded here so they are not silently forgotten. Ordered by what blocks a first run.

## Blocks a run

1. **`ingest` ignores `fetch.py`.** `sources[].urls` and `[].urls` files are parsed
   and then unused, so URL-only sources ingest nothing. Call site belongs in
   `ingest/__init__.py`; until then use `path:` sources. `docs/pc.md` is written
   around this.
2. **`models.yaml` commands unverified.** The train/infer templates are guesses at
   upstream entry points. First `videobox train` will likely fail. Needs pinning
   against a real Wan revision, not more guessing.

## Degrades quality

3. **`prep` never calls `music.py`.** `music_gate` and `audio.music: strip` are inert,
   so music-only stretches reach the voice set.
4. **`dataset` ignores `limits`.** `max_source_gb`, `max_clips`, `max_hours_processed`
   are unenforced; a large `path:` source can fill the disk.
5. **`supplement_floor` unenforced.** Supplement weight is stored, not applied at
   split time, so supplements can crowd out primary clips.

## Unwired or incomplete

6. **`doctor` is only reachable as `python -m videobox.doctor`.** No `doctor`
   subcommand in `cli.py`.
7. **`identity_probe` has no command.** Similarity merge is manual; no
   `ingest --check-identity`.
8. **All thresholds untuned.** `chat.min_score`, `music_gate`, `dedupe_distance`.
   Tune with `--dry-run` on known-good and known-bad files.
9. **`samples/*.yaml` use `urls:`**, which is inert until gap 1 lands.
