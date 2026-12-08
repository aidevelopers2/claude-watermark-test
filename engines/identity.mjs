// Control engine: returns the text unchanged. Useful to check the pipeline end to end:
// passages "rewritten" with it should score the same as the originals.
export async function rewrite(text) {
  return text;
}
