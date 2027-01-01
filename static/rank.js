// How many photos get the red frame: the first 10%, and never fewer than 3.
export function firstCount(photos) {
  return Math.min(photos, Math.max(3, Math.ceil(photos / 10)));
}

// Scored photos first, highest score on top. The rest keep the order they were added in.
export function ranked(photos) {
  const score = (photo) => (photo.state === "scored" ? photo.score : -1);
  return [...photos].sort((a, b) => score(b) - score(a));
}
