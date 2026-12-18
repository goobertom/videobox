# legal

Not legal advice.

## The short version

Training a personal LoRA on captures of one streamer is normal practice. Commercial
redistribution is where it gets murky, and that has nothing to do with you if you are just
generating clips for yourself.

## Stream captures

Chaturbate's terms restrict redistribution of the broadcast without permission, and the
performer holds copyright in their own stream. What that means in practice:

* **Private, personal training** — no permission needed in any real sense.
* **Publishing the LoRA or outputs** — credit the performer and the site; most performers
  are fine with it and some will ask you to stop.
* **Selling outputs** — check the performer's own terms first. Being a paying customer of the
  room helps your case but is not a licence.

Free/preview footage is the same footage for these purposes: the restriction is on
redistribution, not on watching.

## Faces and identity

Some base models (`wan2.1-i2v-14b`) lock identity so hard the output reads as the person.
That is a likeness question, not a copyright one, and it is unregulated in most places —
but keep a line in the dataset card saying whose likeness it is and that the model is
unofficial.

## Base model licences

Whatever you fine-tune carries its own licence. Apache-2.0 (Wan) is permissive; some weights
ship with non-commercial or gated terms. Read the model card before you publish weights
derived from it.

## Practical hygiene

* Keep a `sources.md` next to the dataset: performer handle, capture dates, whether the room
  was free or token-gated.
* Keep `data/clips/report.csv` — it proves which clips came from which source.
* Chat text is not trained on unless a captioner reads it. If you blend subtitles in, note
  that names and viewer handles may leak into captions.
* Voice cloning raises a separate consent question: a convincing clone of a working
  performer is more contentious than a video LoRA. Label voice output as synthetic.
