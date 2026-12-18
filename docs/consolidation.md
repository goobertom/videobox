# Post-merge repair

The first four pull requests overlapped. Everything requested is merged, but the merge
left three classes of drift. This is what each one is and how it was handled.

## 1. Missing modules

`music.py`, `doctor.py`, `ingest/fetch.py`, `ingest/identity.py` and
`identity_probe.py` were requested and then lost. All are restored here. `music.py` and
the chat detector are the two knobs you will actually tune, so both expose a single
scoring function and a threshold rather than a pile of flags.

## 2. Profiles drifted from `Config`

`samples/*.yaml` were written with an `overlay:` wrapper that the loader never had.
They now use the real top-level shape (`paths`, `ingest.sources`, `prep`, `audio`,
`dataset`, `train`, `limits`, `voice`).

Rather than trust that by eye, `python -m videobox.sample` now diffs every key against
the `Config` dataclasses, refuses to write an invalid config, and then re-loads the
result through the real loader. A renamed key fails at scaffold time.

## 3. Two entry points for the same thing

`doctor` had no way to run. It now has a `__main__`:

```sh
python -m videobox.doctor --config config.yaml
```

## Still to wire

- `cli.py` has no `doctor` subcommand yet; `python -m videobox.doctor` is the
  workaround until it does.
- `ingest` does not yet call `ingest/fetch.py` for `ingest.sources[].urls`.
  Directory intake still works; URL intake needs that call added in
  `ingest/__init__.py`.
- `prep` does not yet call `music.py`; `music_gate` is read and unused.
- `dataset.build` does not yet read `limits`, so quota keys are inert.

Each of those is a call site, not a redesign. The modules exist and are tested by
inspection; the wiring is what the next change should cover.
