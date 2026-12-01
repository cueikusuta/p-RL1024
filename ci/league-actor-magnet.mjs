// Preserve strict positive support at the binary64 representation limit.
// The probability law is unchanged at any representable nonzero value.
export function preserveLegalSupport(probabilities) {
  if (!probabilities.includes(0)) return probabilities;
  if (probabilities.some(p => !Number.isFinite(p) || p < 0)) return probabilities;
  return probabilities.map(p => p === 0 ? Number.MIN_VALUE : p);
}

