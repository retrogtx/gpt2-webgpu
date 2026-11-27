// Synthesizes a calm pad to sit under the demo video. No samples and no downloads: the sound is arithmetic, so it has no license.
//   pnpm pad                    writes audio/pad.wav, 100 seconds, 48 kHz stereo
//   pnpm pad --seconds 120      another length
//   pnpm pad --out file.wav     another place
// Four slow chords in D major, each note a sine with two faint overtones, a little detuned between the ears,
// swelling and fading over seconds; a few soft bell notes; a plain reverb. No percussion, nothing sudden.
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const seconds = Number(arg("seconds", "100"));
const out = arg("out", join(import.meta.dirname, "..", "audio", "pad.wav"));
const RATE = 48000;
const count = Math.round(seconds * RATE);
const channels = [new Float32Array(count), new Float32Array(count)];
const hz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);
const TAU = 2 * Math.PI;

// D, B minor, G, A: each chord lasts twelve seconds and overlaps the next by four, so there is never an edge.
const CHORDS = [
  [50, 57, 62, 66, 69],
  [47, 54, 59, 62, 66],
  [43, 50, 55, 59, 62],
  [45, 52, 57, 61, 64],
];
const CHORD_SECONDS = 12;
const OVERLAP_SECONDS = 4;
const DETUNE = 0.0012;
for (let k = 0; k * (CHORD_SECONDS - OVERLAP_SECONDS) < seconds; k++) {
  const start = Math.round(k * (CHORD_SECONDS - OVERLAP_SECONDS) * RATE);
  const length = CHORD_SECONDS * RATE;
  for (const [voice, midi] of CHORDS[k % CHORDS.length].entries()) {
    // Higher notes are quieter, and every note breathes at its own slow rate.
    const level = 0.2 / (1 + (midi - 43) / 18);
    const breath = 0.06 + 0.017 * voice + 0.003 * k;
    for (const [side, channel] of channels.entries()) {
      const f = hz(midi) * (1 + (side === 0 ? -DETUNE : DETUNE));
      for (let i = 0; i < length && start + i < count; i++) {
        const t = i / RATE;
        const edge = Math.min(1, t / OVERLAP_SECONDS, (CHORD_SECONDS - t) / OVERLAP_SECONDS);
        const swell = 0.5 - 0.5 * Math.cos(Math.PI * edge);
        const tremolo = 0.8 + 0.2 * Math.sin(TAU * breath * (start / RATE + t) + voice);
        const phase = TAU * f * (start / RATE + t);
        channel[start + i] += level * swell * tremolo * (Math.sin(phase) + 0.22 * Math.sin(2 * phase) + 0.07 * Math.sin(3 * phase));
      }
    }
  }
}

// A soft bell every few seconds, from the notes the chords share. The same numbers every time: a small fixed generator, not Math.random.
let seed = 20261127;
const random = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
const BELLS = [74, 76, 78, 81, 83, 86];
for (let at = 6 + random() * 2; at < seconds - 6; at += 2.6 + random() * 2.4) {
  const f = hz(BELLS[Math.floor(random() * BELLS.length)]);
  const pan = 0.25 + random() * 0.5;
  const start = Math.round(at * RATE);
  for (let i = 0; i < 6 * RATE && start + i < count; i++) {
    const t = i / RATE;
    const ring = Math.min(1, t / 0.012) * Math.exp(-t / 1.7) * 0.11 * (Math.sin(TAU * f * t) + 0.3 * Math.sin(TAU * 2.01 * f * t) * Math.exp(-t / 0.6));
    channels[0][start + i] += ring * (1 - pan);
    channels[1][start + i] += ring * pan;
  }
}

// Reverb: four feedback delays, each damped, then two all-pass stages, mixed under the dry sound.
for (const [side, channel] of channels.entries()) {
  const wet = new Float32Array(count);
  for (const delay of [1697, 1759, 1621, 1549].map((d) => d + side * 23)) {
    const line = new Float32Array(delay);
    let damped = 0;
    for (let i = 0; i < count; i++) {
      const echo = line[i % delay];
      damped = echo * 0.7 + damped * 0.3;
      line[i % delay] = channel[i] + damped * 0.86;
      wet[i] += echo * 0.25;
    }
  }
  for (const delay of [245, 605]) {
    const line = new Float32Array(delay);
    for (let i = 0; i < count; i++) {
      const held = line[i % delay];
      const through = -0.5 * wet[i] + held;
      line[i % delay] = wet[i] + 0.5 * through;
      wet[i] = through;
    }
  }
  for (let i = 0; i < count; i++) channel[i] = 0.7 * channel[i] + 0.45 * wet[i];
}

// Peak at half of full scale, then 16-bit WAV.
let peak = 0;
for (const channel of channels) for (const sample of channel) peak = Math.max(peak, Math.abs(sample));
const wav = Buffer.alloc(44 + count * 4);
wav.write("RIFF", 0);
wav.writeUInt32LE(36 + count * 4, 4);
wav.write("WAVEfmt ", 8);
wav.writeUInt32LE(16, 16);
wav.writeUInt16LE(1, 20);
wav.writeUInt16LE(2, 22);
wav.writeUInt32LE(RATE, 24);
wav.writeUInt32LE(RATE * 4, 28);
wav.writeUInt16LE(4, 32);
wav.writeUInt16LE(16, 34);
wav.write("data", 36);
wav.writeUInt32LE(count * 4, 40);
for (let i = 0; i < count; i++) for (let side = 0; side < 2; side++) wav.writeInt16LE(Math.round((channels[side][i] / peak) * 0.5 * 32767), 44 + i * 4 + side * 2);
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, wav);
console.log("Wrote " + out + " (" + seconds + " s, 48 kHz stereo, peak at -6 dBFS)");
