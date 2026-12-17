# Personal use and the audio problem

Captures are yours to train on locally. Distribution of a trained LoRA is a
greyer area, and the audio needs more care than the video.

## Video

A stream capture is a recording of one person performing. Training a private
LoRA on it is uncontroversial. Publishing the weights is common practice but
not settled — treat it as "probably fine, credit the performer".

## The music bed

This is the part that bites. Many cam streams run licensed or DMCA-flagged
music under the performance. That music is inside your training audio, and the
resulting model can reproduce fragments of it.

- Fine for local/private generation.
- If you ship clips publicly, the music fragment is a claim surface.
- `audio.music: strip` gives you a voice-only set for the voice model, which is
  the safer artefact to publish. Keep the full mix only for the video model.
- Performer's own voice is the performer's; a cloned voice can speak text that
  sounds like them reading a script. Label it as synthetic.

## Chat overlay

Chat text is viewer-written. Not a rights problem, but it leaks usernames and
occasionally personal asides into generated frames. `chat.action: blur` keeps
the look without the text; `crop` removes it entirely.

## Supplements

Third-party footage of the same person (interviews, other rooms, archives)
trains fine and is usually worth it for likeness. Note the source per file so
you can pull a source later if it turns out to restrict training use. The
manifest keeps `source` and `role` for exactly this.

## What this project does not do

- No login/token handling. Free-tier and unlocked rooms only; token-gated
  content needs a manual download first.
- No redistribution of the base model weights. You pull those yourself under
  their own licence.
