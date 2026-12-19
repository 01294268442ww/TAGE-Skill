"""TAGE-Skill v2: Disagreement-gated DiD log-odds margin credit assignment and safe pruning."""

from .core import (
    TageLedger,
    TageScorer,
    actions_equal,
    extract_suffix_logprob,
    format_action_json,
)

__all__ = [
    "TageLedger",
    "TageScorer",
    "actions_equal",
    "extract_suffix_logprob",
    "format_action_json",
]
