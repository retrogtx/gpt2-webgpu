# Music for the demo video

The recording of the tour is silent. `pnpm score` puts a music track under it without re-encoding the picture, and two tracks have been used. The published video, [docs/video/demo.mp4](../video/demo.mp4), carries the first of them. Neither audio file is in this repository: `audio/` is ignored by git, and the two commands below put both files back.

| Track | What it is | License | How to get it |
| --- | --- | --- | --- |
| `audio/first-light-particles.wav` | "First Light Particles", a calm piano and ambient piece by Yoiyami: soft piano, slow pads, no percussion. 131.7 s, 48 kHz stereo. | CC0 1.0 Universal (public domain dedication). The source page says: "This track is CC0 (public domain) — free to use in any project, no attribution required (though appreciated)." | `mkdir -p audio && curl -L -o audio/first-light-particles.wav https://opengameart.org/sites/default/files/first_light_particles_0.wav` |
| `audio/pad.wav` | A pad synthesized by `scripts/pad.ts`: four slow chords in D major from sine waves, a few soft bell notes, a plain reverb. 100 s, 48 kHz stereo. | None needed. It is arithmetic written for this project, with no samples. | `pnpm pad` |

Source page for the first track: <https://opengameart.org/content/first-light-particles-%E2%80%93-cc0-atmospheric-pianoambient-track>, author <https://opengameart.org/users/yoiyami>, read and downloaded on 2026-11-27 (25,290,280 bytes, SHA-256 `f0538a1a67450cc1d5e305fad5bc0d5d422ad809f720d695ab356e55fbe40fc5`). CC0 allows redistribution, so the file could be committed; it is left out only for its size. The license text is at <https://creativecommons.org/publicdomain/zero/1.0/legalcode>.

## Putting a track on a take

```
pnpm record                                              # renders/demo.mp4, silent
pnpm score --track audio/first-light-particles.wav       # renders/demo-first-light-particles.mp4
pnpm score --track audio/pad.wav                         # renders/demo-pad.mp4

pnpm versus:video                                        # renders/demo-versus.mp4: the take with the comparison card after it, silent
pnpm score --video renders/demo-versus.mp4 --track audio/first-light-particles.wav      # renders/demo-versus-first-light-particles.mp4
```

`pnpm score` copies the video stream, loops the track if it is shorter than the video, fades it in over the title card and out over the last four seconds, brings it to -20 LUFS integrated with one fixed gain (no compressor), keeps the true peak under -1.5 dBTP, encodes AAC at 192 kb/s, and prints the loudness and true peak it measures on the finished file. `--lufs -23` makes a quieter bed.

Nobody has listened to either mix: they were made and measured by script. On the recording of 2026-11-27:

| Version | Gain applied | Integrated loudness | True peak |
| --- | ---: | ---: | ---: |
| First Light Particles | +0.9 dB | -20.0 LUFS | -5.9 dBTP |
| First Light Particles, on the take with the comparison card after it (the published video, 103.5 s) | +0.6 dB | -20.0 LUFS | -6.1 dBTP |
| Synthesized pad | -3.6 dB | -20.0 LUFS | -9.6 dBTP |
