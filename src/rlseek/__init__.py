"""RLSeek components: CoT/CoT-Seek prompts, GRPO reward with quotation penalty, and metrics."""

from .prompts import build_rlseek_prompt, build_chat_messages
from .reward import (
    SuffixAutomaton,
    longest_common_substring,
    extract_hallucination_dict,
    compute_rlseek_score,
    make_trl_reward_funcs,
)

__all__ = [
    "build_rlseek_prompt",
    "build_chat_messages",
    "SuffixAutomaton",
    "longest_common_substring",
    "extract_hallucination_dict",
    "compute_rlseek_score",
    "make_trl_reward_funcs",
]
