"""
Prompt templates reproduced verbatim from RLSeek (ACL 2026), Appendix B (Figures 7, 8, 9).

Supports two modes:
- mode="cot": Standard step-by-step CoT verification without explicit quoting requirement.
- mode="cot_seek": RLSeek's active evidence-quoting CoT (requires <quote>...</quote> at every step).
"""

from typing import Dict, List


SEEK_BLOCK_SUMMARY = """If this step is used to verify whether some part of the summary contains hallucinations, you MUST follow the instructions below:
- First, using only the original document, locate and quote the most relevant, precise, and shortest self-contained evidence from the original document for this verification step. Place each evidence verbatim inside: <quote>...</quote>.
- Then, explain how the evidence supports your evaluation of this part (supported or hallucinated). If key evidence is missing, explicitly state the missing evidence and why it indicates hallucination. If this part contains hallucination, list all hallucinated text spans.
"""

SEEK_BLOCK_QA = """If this step is used to verify whether some part of the answer contains hallucinations, you MUST follow the instructions below:
- First, using only the related passages, locate and quote the most relevant, precise, and shortest self-contained evidence from the related passages for this verification step. Place each evidence verbatim inside: <quote>...</quote>.
- Then, explain how the evidence supports your evaluation of this part (supported or hallucinated). If key evidence is missing, explicitly state the missing evidence and why it indicates hallucination. If this part contains hallucination, list all hallucinated text spans.
"""

SEEK_BLOCK_DATA2TXT = """If this step is used to verify whether some part of the article contains hallucinations, you MUST follow the instructions below:
- First, using only the structured data, locate and quote the most relevant, precise, and shortest self-contained evidence from the structured data for this verification step. Place each evidence verbatim inside: <quote>...</quote>.
- Then, explain how the evidence supports your evaluation of this part (supported or hallucinated). If key evidence is missing, explicitly state the missing evidence and why it indicates hallucination. If this part contains hallucination, list all hallucinated text spans.
"""


def build_rlseek_prompt(
    task_type: str,
    reference: str,
    response: str,
    question: str = "",
    mode: str = "cot_seek",
) -> str:
    """
    Build the exact prompt used in RLSeek for RAGTruth tasks ('QA', 'Summary', 'Data2txt').

    Args:
        task_type: One of 'QA', 'Summary', 'Data2txt'.
        reference: Grounding source text / passages / JSON string.
        response: LLM-generated output text to verify for hallucinated spans.
        question: User question (required when task_type == 'QA').
        mode: 'cot_seek' (with <quote> instruction) or 'cot' (baseline CoT without <quote>).
    """
    if mode not in ("cot_seek", "cot"):
        raise ValueError(f"Unsupported mode={mode!r}. Expected 'cot_seek' or 'cot'.")

    use_seek = mode == "cot_seek"

    if task_type == "QA":
        header = (
            f"Below is a question:\n{question}\n"
            f"Below are the related passages:\n{reference}\n"
            f"Below is an answer:\n{response}\n"
            f"Your task is to determine whether the answer contains hallucinations.\n"
        )
        seek_block = SEEK_BLOCK_QA if use_seek else ""
    elif task_type == "Summary":
        header = (
            f"Below is the original document:\n{reference}\n"
            f"Below is a summary of the document:\n{response}\n"
            f"Your task is to determine whether the summary contains hallucinations.\n"
        )
        seek_block = SEEK_BLOCK_SUMMARY if use_seek else ""
    elif task_type == "Data2txt":
        header = (
            f"Below is structured data in JSON format:\n{reference}\n"
            f"Below is an overview article written in accordance with the structured data:\n{response}\n"
            f"Your task is to determine whether the article contains hallucinations.\n"
        )
        seek_block = SEEK_BLOCK_DATA2TXT if use_seek else ""
    else:
        raise ValueError(f"Unknown task_type={task_type!r}. Expected 'QA', 'Summary', or 'Data2txt'.")

    body = (
        "First, provide reasoning in a step-by-step format:\n"
        "## Step 1: <your first reasoning step, briefly state what you are going to check in this step>\n"
        f"{seek_block}"
        "## Step 2: <your next reasoning step, also describe what you are going to check in this step>\n"
        "(For later steps, follow the same pattern.)\n"
        "...(add as many steps as needed)\n"
        "Then, compile the labeled hallucinated spans into a JSON dict, with a key "
        "hallucination list and its value as a list of hallucinated spans. If there are hallucinations, output:\n"
        "```json\n"
        '{"hallucination list": ["hallucination span1", "hallucination span2"]}\n'
        "```\n"
        "Otherwise, use:\n"
        "```json\n"
        '{"hallucination list": []}\n'
        "```\n"
        'Now begin your output, starting with "##".'
    )
    return header + body


def build_chat_messages(
    task_type: str,
    reference: str,
    response: str,
    question: str = "",
    mode: str = "cot_seek",
) -> List[Dict[str, str]]:
    """Build standard OpenAI/HuggingFace chat message list for Qwen2.5-Instruct."""
    user_content = build_rlseek_prompt(
        task_type=task_type,
        reference=reference,
        response=response,
        question=question,
        mode=mode,
    )
    return [{"role": "user", "content": user_content}]
