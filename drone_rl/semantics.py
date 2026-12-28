"""In-memory fixtures matching the six fields in vlm-sft. No model or data files."""
from dataclasses import dataclass

import numpy as np

VOCAB = {
    "category": ("bottle", "cap", "foam", "polythene", "shoe", "wrapper"),
    "visibility": ("clear", "partial", "poor"),
    "vegetation": ("separate", "touching", "overlap", "unknown"),
    "wrap_sign": ("visible", "not_seen", "unknown"),
    "exposed_edge": ("yes", "no", "unknown"),
    "near_structure": ("yes", "no", "unknown"),
}
SEMANTIC_DIM = sum(map(len, VOCAB.values()))


def encode(fields):
    """One hot per field, in VOCAB order. 'unknown' has its own bit."""
    result = np.zeros(SEMANTIC_DIM, dtype=np.float32)
    offset = 0
    for name, choices in VOCAB.items():
        result[offset + choices.index(fields[name])] = 1
        offset += len(choices)
    return result


@dataclass(frozen=True)
class MockTarget:
    fields: dict[str, str]
    # Mutually exclusive outcome probabilities, hidden from the policy.
    success: float
    tangle: float


def fixture(values, success, tangle):
    return MockTarget(dict(zip(VOCAB, values.split(), strict=True)), success, tangle)


# Illustrative assumptions, not measured probabilities. The remaining mass is a miss.
MOCKS = (
    fixture("bottle clear separate not_seen yes no",       .95, .01),
    fixture("bottle partial touching unknown yes yes",     .55, .12),
    fixture("cap clear separate not_seen yes no",          .80, .02),
    fixture("cap poor overlap unknown unknown unknown",     .20, .30),
    fixture("foam clear separate not_seen yes no",         .92, .02),
    fixture("foam partial touching not_seen yes yes",      .67, .07),
    fixture("polythene poor overlap visible no yes",       .08, .68),
    fixture("polythene clear separate not_seen yes no",    .77, .05),
    fixture("shoe partial unknown unknown unknown no",     .35, .15),
    fixture("shoe clear separate not_seen yes no",         .68, .04),
    fixture("wrapper partial overlap visible no unknown",  .12, .60),
    fixture("wrapper clear touching not_seen yes no",      .72, .08),
)
