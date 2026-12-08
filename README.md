# Does rewriting remove a text watermark? An open test

This repository answers one question with published data and scripts: when an AI-written passage carries a statistical text watermark, how much of that watermark can a detector still find after the passage is rewritten?

Claude's own watermark could not be tested, because Anthropic's detector is not public. Anthropic has said its watermark uses the technique Google DeepMind introduced ([announcement](https://www.anthropic.com/news/claude-text-watermark)), so this test uses **open** watermarks of that kind instead: the open SynthID-Text implementation and the KGW "green list" scheme, with keys we made up, on passages written by a small open model. The results describe how rewriting affects these open watermarks. They are not a measurement of Claude's watermark, and they say nothing about what Anthropic's detector would report for any text.

Run date: 27 November 2026. A summary is also published at https://removeclaudewatermark.com/watermark-test.

## Results

Passages flagged as watermarked, out of 40 per watermark scheme (detection threshold z > 2.326, a one-sided 1% false-positive level):

| Condition | Median share of 5-word sequences copied from the original | SynthID-Text flagged | KGW flagged |
| --- | --- | --- | --- |
| Before any rewrite | 100% | 39 / 40 | 39 / 40 |
| Full rewrite, ClaudeRewrite engine (version of 27 Nov 2026) | 1.6% | 0 / 40 | 7 / 40 |
| Full rewrite, earlier ClaudeRewrite engine (live until 27 Nov 2026) | 6.2% | 1 / 40 | 16 / 40 |
| Opening ~20% left untouched, rest rewritten | 23.6% | 4 / 40 | 19 / 40 |
| Opening ~40% left untouched, rest rewritten | 42.5% | 19 / 40 | 33 / 40 |
| Opening ~60% left untouched, rest rewritten | 61.4% | 37 / 40 | 39 / 40 |

Where each number comes from:

- Flagged counts: `results/summary.json`, keys `detection.synthid.<engine>.detected` and `detection.kgw.<engine>.detected`, where `<engine>` is `none`, `current`, `previous`, `keep20`, `keep40` or `keep60`. They can be recounted directly from `results/scores.jsonl` (rows with that `engine` and `scheme`, counting `synthid_z` or `kgw_z` above 2.326).
- Copied 5-word sequences: `results/summary.json`, key `rewrite.<engine>.median_leftover_5_word_sequences`. For the "before" row the text is the original, so the share is 100% by definition.

False positives on the 40 passages generated with no watermark (`results/summary.json`, key `false_positives`):

| Unmarked passages | SynthID-Text detector flagged | KGW detector flagged |
| --- | --- | --- |
| Before any rewrite | 0 / 40 | 0 / 40 |
| After full rewrite (27 Nov 2026 engine) | 0 / 40 | 2 / 40 |
| After full rewrite (earlier engine) | 0 / 40 | 0 / 40 |

As a further check (`results/summary.json`, key `null`), each detector was run on the 80 original passages that never carried its watermark. SynthID-Text: mean z -0.67, 0 of 80 flagged. KGW: mean z 0.12, 1 of 80 flagged.

What the numbers show, in short:

- Both open watermarks were found in 39 of 40 original passages.
- After a full rewrite, the SynthID-Text detector flagged 0 of 40. The KGW detector still flagged 7 of 40. KGW ties each word choice only to the single token before it, so short runs of the original wording carry more of its signal.
- Leaving original wording in place keeps the watermark. With about 40% of each passage left as it was, SynthID-Text still flagged 19 of 40 and KGW 33 of 40. With about 60% left, they flagged 37 and 39.

## Setup

**Prompts.** `prompts.json` holds 40 everyday writing prompts (client emails, product descriptions, policy summaries, explainers), each asking for about 250 words.

**Generator model.** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), run through Hugging Face `transformers`. Sampling: temperature 0.8, top-k 40, 280 to 400 new tokens, seed `1000 + prompt index`. System prompt: "You are a professional writer. Write clear, natural prose in full paragraphs. Do not use headings or bullet points."

**Passages.** Each prompt was answered three times: once unmarked, once with SynthID-Text and once with KGW. That gives 40 passages per scheme, 120 in total. Median length (`results/summary.json`, key `passages`): SynthID-Text 275 words (336 tokens), KGW 281 words (344 tokens), unmarked 266 words (327 tokens).

**Watermarks.** Both are the implementations that ship with `transformers`. Settings are in `wm_config.py`.

- SynthID-Text (`SynthIDTextWatermarkingConfig`): 30 keys, `ngram_len` 5, so each token choice is tied to the 4 tokens before it.
- KGW (`WatermarkingConfig`): green-list ratio 0.25, bias 2.0, seeding scheme `lefthash`, context width 1.

**Detectors.** `detect.py`.

- SynthID-Text: the mean-score detector from the SynthID-Text paper, turned into a z-value. Positions whose context already appeared earlier in the passage are skipped. This is the simple detector; the paper's trained Bayesian detector is stronger.
- KGW: the z-score from `transformers.WatermarkDetector`.
- A passage counts as flagged when its z-value is above 2.326.

**Rewriting.** Every passage (unmarked, SynthID-Text and KGW) was rewritten in full by ClaudeRewrite's rewriting engine, an LLM-based rewriter. Two versions were tested: the version live on 27 November 2026 (`current` in the data) and the version live before it (`previous`). The engine's code is not public and is not in this repository; its outputs are, in `results/rewritten-*.jsonl`.

**Partial rewrites.** `make_partial.py` keeps the opening sentences that make up about 20%, 40% or 60% of each watermarked passage exactly as they were and sends only the rest to the rewriter (the 27 Nov 2026 engine). `rewrite.mjs` joins the two parts again. These are spliced conditions, not natural light edits: they show what happens to detection when part of the original wording survives unchanged.

## Files

| Path | Contents |
| --- | --- |
| `prompts.json` | The 40 prompts |
| `wm_config.py` | Model, watermark keys and settings, threshold |
| `generate.py` | Generates the unmarked, SynthID-Text and KGW passages |
| `make_partial.py` | Builds the partial-rewrite inputs |
| `rewrite.mjs` | Sends passages to a rewriter (pluggable engine module) |
| `engines/identity.mjs` | Control engine that returns the text unchanged |
| `detect.py` | Scores every passage with both detectors |
| `summarize.py` | Writes `results/summary.json` |
| `results/generated.jsonl` | The 120 original passages |
| `results/partial-input-{20,40,60}.jsonl` | Kept and to-be-rewritten parts for the partial conditions |
| `results/rewritten-{current,previous}.jsonl` | Full rewrites, 120 each |
| `results/rewritten-keep{20,40,60}.jsonl` | Partial rewrites, 80 each (watermarked passages only) |
| `results/scores.jsonl` | 600 rows: z-values for every passage in every condition |
| `results/summary.json` | All counts and medians used above |

## Reproduce it

You need Python 3.10 or newer and Node.js 18 or newer.

```bash
git clone https://github.com/aidevelopers2/claude-watermark-test.git
cd claude-watermark-test
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**1. Recount the published numbers (no model needed).**

```bash
.venv/bin/python summarize.py results
```

This rebuilds `results/summary.json` from the published passages and scores.

**2. Rescore the published passages.**

```bash
.venv/bin/python detect.py results/scores.jsonl results/generated.jsonl results/rewritten-*.jsonl
.venv/bin/python summarize.py results
```

Important: the published passages were generated on an Apple Silicon Mac (the `mps` device). The `transformers` watermark code builds its random tables with a device-specific generator, so these passages only score as watermarked when `detect.py` runs on the same kind of device. On a CPU or CUDA machine, run step 3 first and score your own passages.

**3. Run the whole test from scratch.**

```bash
mkdir -p mine
.venv/bin/python generate.py prompts.json mine/generated.jsonl

# full rewrite; replace engines/identity.mjs with the rewriter you want to test
node rewrite.mjs mine/generated.jsonl mine/rewritten-current.jsonl engines/identity.mjs current

# partial rewrites
for k in 20 40 60; do
  .venv/bin/python make_partial.py mine/generated.jsonl mine/partial-input-$k.jsonl 0.$k
  node rewrite.mjs mine/partial-input-$k.jsonl mine/rewritten-keep$k.jsonl engines/identity.mjs keep$k
done

.venv/bin/python detect.py mine/scores.jsonl mine/generated.jsonl mine/rewritten-*.jsonl
.venv/bin/python summarize.py mine
```

A rewriter engine is any ES module that exports `async function rewrite(text)` and returns the rewritten text. `engines/identity.mjs` returns the text unchanged, so with it every "rewritten" passage should score as its original did. `generate.py` and `rewrite.mjs` skip passages that are already done, so an interrupted run can be restarted. Generated text can differ between machines and library versions even with the same seeds, so expect similar rates, not identical passages. The exact `torch` and `transformers` versions used in the published run were not recorded; SynthID-Text needs `transformers` 4.46 or newer.

## Limitations

- **Open watermarks only, not Claude's.** The watermarks, keys and detectors here are open implementations with keys we chose. Claude's watermark uses its own keys, settings and model, and Anthropic's detector is not public, so nobody outside Anthropic's approved list can check text against it. These results do not show what that detector would say about any passage.
- **Small model.** The passages come from a 0.5-billion-parameter model. Its drafts are rougher than text from a large model, and the rewriter changed them more heavily than it changes polished text. On two polished passages written by Claude, the earlier engine version left 39% and 44% of 5-word sequences in place. The partial-rewrite rows show what rewrites that light do to detection.
- **Short passages.** About 275 words each. Longer text gives a detector more tokens to work with.
- **Simple SynthID-Text detector.** The mean-score detector, not the paper's trained detector, which is stronger.
- **Small sample.** 40 passages per watermark, English only, business and everyday topics. With 40 passages, each count has a wide margin of error.
- **One rewriter.** Only ClaudeRewrite's engine was tested. Other rewriters, or manual editing, may give different results.
- **Device dependence.** Scores from `transformers` watermark code depend on the device type used, as described above.

## Who made this

Made by the ClaudeRewrite team, https://removeclaudewatermark.com. We make the rewriting tool tested here, so we are a vendor with an interest in the result. So every passage, score and detector script is published: you can recount every number, and rerun the detectors on passages you generate yourself. The rewriter itself is closed source.

## Citation

See `CITATION.cff`, or cite as: ClaudeRewrite team (2026). *Does rewriting remove a text watermark? An open test.* https://github.com/aidevelopers2/claude-watermark-test

## License

MIT, see `LICENSE`. The passages were generated with Qwen2.5-0.5B-Instruct (Apache-2.0).
