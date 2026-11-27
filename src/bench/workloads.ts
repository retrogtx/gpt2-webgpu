// The texts speculative decoding is measured on. They were chosen before anything was
// measured: two on which copying from the text so far should work, one on which it should
// not, and the one GPT-2 small produces on its own when left to greedy decoding.

export interface Workload {
  name: string;
  kind: "favourable" | "prose" | "repetition";
  about: string;
  prompt: string;
  temperature: number;
  topK: number;
  seed: number;
}

const GREEDY = { temperature: 0, topK: 0, seed: 0 };
const SAMPLED = { temperature: 0.8, topK: 40, seed: 1 };

const CODE =
  "def get_name(self):\n    return self.name\n\n" +
  "def set_name(self, value):\n    self.name = value\n\n" +
  "def get_email(self):\n    return self.email\n\n" +
  "def set_email(self, value):\n    self.email = value\n\n" +
  "def get_phone(self):\n";

const FORECAST =
  "Weather for the week.\n" +
  "Monday: rain in the morning, high of 12 degrees, wind from the west.\n" +
  "Tuesday: rain in the morning, high of 14 degrees, wind from the north.\n" +
  "Wednesday: sun in the afternoon, high of 18 degrees, wind from the west.\n" +
  "Thursday:";

const PROSE =
  "The ferry to the island runs twice a day in winter, and the second crossing is the one the islanders use. " +
  "It leaves the mainland at four, when the school bus has come down the hill and the shop has sent over its boxes, " +
  "and it takes forty minutes if the tide is with it. Nobody on board looks at the view. They have seen it, and in " +
  "January there is not much of it to see. What they watch is the weather coming up the channel, because";

export const WORKLOADS: Workload[] = [
  { name: "code", kind: "favourable", about: "code with a repeated shape (getters and setters), greedy", prompt: CODE, ...GREEDY },
  { name: "list", kind: "favourable", about: "a list whose entries share a frame (a week's weather), greedy", prompt: FORECAST, ...GREEDY },
  { name: "code-sampled", kind: "favourable", about: "the same code prompt, sampled at temperature 0.8 with top-k 40", prompt: CODE, ...SAMPLED },
  { name: "prose", kind: "prose", about: "ordinary prose, sampled at temperature 0.8 with top-k 40", prompt: PROSE, ...SAMPLED },
  { name: "loop", kind: "repetition", about: "GPT-2 small's own greedy continuation of a short prompt, which settles into a loop", prompt: "Hello, I'm a language model,", ...GREEDY },
];
