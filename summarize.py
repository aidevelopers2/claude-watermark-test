"""Turn the raw files into summary.json (the numbers in README.md).

    python summarize.py results/

Reads generated.jsonl, rewritten-*.jsonl and scores.jsonl from the folder and
writes summary.json there. Detection is counted at the one-sided 1%
false-positive threshold for a standard normal score (z above 2.326).
"""
import glob
import json
import re
import statistics
import sys

from wm_config import KGW_ARGS, MODEL_ID, SYNTHID_ARGS, Z_THRESHOLD

folder = sys.argv[1].rstrip("/")


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


generated = {r["id"]: r for r in load(f"{folder}/generated.jsonl")}
rewrites = {}
for path in sorted(glob.glob(f"{folder}/rewritten-*.jsonl")):
    for r in load(path):
        rewrites[(r["id"], r["engine"])] = r
scores = {(r["id"], r["engine"]): r for r in load(f"{folder}/scores.jsonl")}


def tokens(text):
    return re.findall(r"[^\W_]+(?:[%.'-][^\W_]+)*%?", text.lower())


def leftover(original, rewritten, n=5):
    """Share of the rewrite's n-word sequences that also appear in the original."""
    a, b = tokens(original), tokens(rewritten)
    seen = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    grams = [tuple(b[i:i + n]) for i in range(len(b) - n + 1)]
    return sum(g in seen for g in grams) / max(1, len(grams))


def words_changed(original, rewritten):
    """Share of the rewrite's words that are not part of the longest in-order match with the original."""
    import difflib

    a, b = tokens(original), tokens(rewritten)
    kept = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return 1 - kept / max(1, len(b))


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "detected": sum(v > Z_THRESHOLD for v in values),
        "detected_share": round(sum(v > Z_THRESHOLD for v in values) / len(values), 3),
        "median_z": round(statistics.median(values), 2),
        "min_z": round(min(values), 2),
        "max_z": round(max(values), 2),
    }


engines = ["none"] + sorted({engine for (_, engine) in rewrites})
summary = {
    "model": MODEL_ID,
    "z_threshold": Z_THRESHOLD,
    "synthid": {"ngram_len": SYNTHID_ARGS["ngram_len"], "keys": len(SYNTHID_ARGS["keys"])},
    "kgw": {k: KGW_ARGS[k] for k in ("greenlist_ratio", "bias", "seeding_scheme", "context_width")},
    "passages": {},
    "detection": {},
    "false_positives": {},
    "null": {},
    "rewrite": {},
}

by_scheme = {}
for row in generated.values():
    by_scheme.setdefault(row["scheme"], []).append(row)
for scheme, rows in by_scheme.items():
    summary["passages"][scheme] = {
        "n": len(rows),
        "median_words": int(statistics.median(len(r["text"].split()) for r in rows)),
        "median_tokens": int(statistics.median(r["tokens"] for r in rows)),
    }

for scheme, key in (("synthid", "synthid_z"), ("kgw", "kgw_z")):
    summary["detection"][scheme] = {}
    for engine in engines:
        values = [scores[(r["id"], engine)][key] for r in by_scheme.get(scheme, []) if (r["id"], engine) in scores]
        summary["detection"][scheme][engine] = describe(values)
    # the unmarked passages, scored by this detector, before and after rewriting
    summary["false_positives"][scheme] = {}
    for engine in engines:
        values = [scores[(r["id"], engine)][key] for r in by_scheme.get("unmarked", []) if (r["id"], engine) in scores]
        summary["false_positives"][scheme][engine] = describe(values)

# How each detector scores passages that never carried its watermark (unmarked
# ones and those marked with the other scheme), as a check that the 1% level holds.
summary["null"] = {}
for scheme, key in (("synthid", "synthid_z"), ("kgw", "kgw_z")):
    values = [r[key] for (i, engine), r in scores.items() if engine == "none" and r["scheme"] != scheme and r[key] is not None]
    summary["null"][scheme] = {
        "n": len(values),
        "mean_z": round(statistics.mean(values), 2),
        "sd_z": round(statistics.stdev(values), 2),
        "flagged": sum(v > Z_THRESHOLD for v in values),
    }

for engine in engines[1:]:
    pairs = [(generated[i]["text"], r["text"]) for (i, e), r in rewrites.items() if e == engine and i in generated]
    summary["rewrite"][engine] = {
        "n": len(pairs),
        "median_leftover_5_word_sequences": round(statistics.median(leftover(a, b) for a, b in pairs), 3),
        "median_words_changed": round(statistics.median(words_changed(a, b) for a, b in pairs), 3),
        "median_seconds": round(statistics.median(r["seconds"] for (i, e), r in rewrites.items() if e == engine), 1),
    }

json.dump(summary, open(f"{folder}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
