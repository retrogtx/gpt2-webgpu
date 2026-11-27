// Puts a music track under a recording of the tour, without touching the picture.
//   pnpm score --track audio/pad.wav                       renders/demo.mp4 -> renders/demo-pad.mp4
//   pnpm score --video a.mp4 --track b.wav --out c.mp4     other files
//   pnpm score --track b.wav --lufs -22                     a quieter bed (default -20 LUFS integrated)
// The video stream is copied, not re-encoded. The track is looped if it is shorter than the video, faded in
// over the title card (its length is read from demo-run.json beside the video, else 4.5 s), faded out over
// the last 4 seconds so it ends with the end card, brought to the target loudness with one fixed gain
// (no compressor), kept under -1.5 dBTP, and encoded as AAC. The loudness and true peak of the finished
// file are measured with ffmpeg's ebur128 and printed.
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { basename, dirname, extname, join } from "node:path";

const arg = (name: string, fallback: string) => {
  const at = process.argv.indexOf("--" + name);
  return at === -1 ? fallback : process.argv[at + 1];
};
const video = arg("video", join(import.meta.dirname, "..", "renders", "demo.mp4"));
const track = arg("track", "");
if (!track) throw new Error("Name a track: pnpm score --track audio/pad.wav");
const out = arg("out", join(dirname(video), basename(video, extname(video)) + "-" + basename(track, extname(track)) + ".mp4"));
const target = Number(arg("lufs", "-20"));
const PEAK_LIMIT = -1.5;
const FADE_OUT = 4;

const length = Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video], { encoding: "utf8" }));
const runFile = join(dirname(video), basename(video, extname(video)) + "-run.json");
const beats: { beat: string; at: number }[] = existsSync(runFile) ? JSON.parse(readFileSync(runFile, "utf8")).beats : [];
const fadeIn = beats[1]?.at ?? 4.5;
const fades = "afade=t=in:st=0:d=" + fadeIn.toFixed(2) + ",afade=t=out:st=" + (length - FADE_OUT).toFixed(2) + ":d=" + FADE_OUT;

/** Integrated loudness (LUFS) and true peak (dBTP) of what ffmpeg is given, from the summary ebur128 prints. */
const measure = (inputs: string[], filter: string) => {
  const result = spawnSync("ffmpeg", ["-hide_banner", "-nostats", ...inputs, "-af", filter + "ebur128=peak=true", "-f", "null", "-"], { encoding: "utf8", maxBuffer: 256 * 2 ** 20 });
  const summary = result.stderr.slice(result.stderr.lastIndexOf("Summary:"));
  const loudness = Number(/I:\s+(-?[\d.]+) LUFS/.exec(summary)?.[1]);
  const peak = Number(/Peak:\s+(-?[\d.]+) dBFS/.exec(summary)?.[1]);
  if (!Number.isFinite(loudness) || !Number.isFinite(peak)) throw new Error("ffmpeg did not report loudness:\n" + result.stderr.slice(-2000));
  return { loudness, peak };
};

const source = ["-stream_loop", "-1", "-i", track, "-t", length.toFixed(3)];
const raw = measure(source, fades + ",");
// One gain for the whole track: enough to reach the target, less if the peak would pass the limit.
let gain = Math.min(target - raw.loudness, PEAK_LIMIT - 0.5 - raw.peak);
let mixed = { loudness: 0, peak: 0 };
for (let attempt = 0; attempt < 3; attempt++) {
  execFileSync(
    "ffmpeg",
    ["-y", "-loglevel", "error", "-i", video, ...source, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", fades + ",volume=" + gain.toFixed(2) + "dB", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", length.toFixed(3), "-movflags", "+faststart", out],
    { stdio: "inherit" },
  );
  mixed = measure(["-i", out], "");
  // Encoding can lift a peak a little; if it passed the limit, come down by that much and encode again.
  if (mixed.peak <= PEAK_LIMIT) break;
  gain -= mixed.peak - PEAK_LIMIT + 0.3;
}
console.log("Track         " + track + " (" + raw.loudness.toFixed(1) + " LUFS, " + raw.peak.toFixed(1) + " dBTP after the fades)");
console.log("Gain          " + gain.toFixed(1) + " dB; fade in " + fadeIn.toFixed(1) + " s, fade out " + FADE_OUT + " s");
console.log("Finished file " + mixed.loudness.toFixed(1) + " LUFS integrated, true peak " + mixed.peak.toFixed(1) + " dBTP, AAC 192 kb/s, video stream copied");
console.log("Wrote " + out);
if (mixed.peak > PEAK_LIMIT) {
  console.error("The true peak is above " + PEAK_LIMIT + " dBTP.");
  process.exitCode = 1;
}
