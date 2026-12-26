"""
End-to-end automated unit tests verifying:
1. RLSeek prompts (`cot` vs `cot_seek`), SuffixAutomaton LCS, Quotation Penalty, Span-F1, and TRL reward wrapper.
2. RLSeek standalone evaluation metrics (Dataset-level Span-F1, Sample-level Binary F1/FNR/FPR, Valid Quote %).
3. QA3 3-configuration RAG pipeline (`Standard RAG`, `RAG + Verifier`, `Iterative RAG + Verifier`) on a multi-hop QA scenario.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rlseek.prompts import build_rlseek_prompt
from src.rlseek.reward import (
    calculate_quotation_penalty,
    compute_rlseek_score,
    longest_common_substring,
    make_trl_reward_funcs,
)
from src.rlseek.evaluate import evaluate_predictions
from src.qa3.models import BaseLLMEngine
from src.qa3.retriever import BM25Retriever, DocumentChunk
from src.qa3.pipeline import run_qa3_benchmark


class MockMultiHopEngine(BaseLLMEngine):
    """
    Deterministic mock LLM simulating a realistic 2-hop QA scenario:
    Question: "In which city is the alma mater of the author of 'Silent Horizon' located?"
    - Hop 1 passage: "'Silent Horizon' is a novel written by Clara Vance in 2018."
    - Hop 2 passage: "Clara Vance graduated from McGill University, which is located in Montreal."
    """

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        use_verifier_adapter: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        prompt = messages[-1]["content"]

        # 1. Verifier mode
        if use_verifier_adapter:
            has_hop2 = "McGill University, which is located in Montreal" in prompt
            is_guessing_boston = "located in Boston" in prompt
            if has_hop2 and "Montreal" in prompt:
                return (
                    "## Step 1: Check author and alma mater location.\n"
                    "<quote>'Silent Horizon' is a novel written by Clara Vance in 2018.</quote>\n"
                    "<quote>Clara Vance graduated from McGill University, which is located in Montreal.</quote>\n"
                    "Both claims are directly supported by the passages.\n"
                    '```json\n{"hallucination list": []}\n```'
                )
            if is_guessing_boston:
                return (
                    "## Step 1: Check author of Silent Horizon.\n"
                    "<quote>'Silent Horizon' is a novel written by Clara Vance in 2018.</quote>\n"
                    "Supported.\n"
                    "## Step 2: Check whether Clara Vance's alma mater is located in Boston.\n"
                    "<quote>'Silent Horizon' is a novel written by Clara Vance in 2018.</quote>\n"
                    "Key evidence is missing: the passages do not mention Clara Vance's university or Boston.\n"
                    '```json\n{"hallucination list": ["located in Boston"]}\n```'
                )
            # Conservatively revised answer ("Insufficient information")
            return (
                "## Step 1: Verify abstention statement.\n"
                "<quote>'Silent Horizon' is a novel written by Clara Vance in 2018.</quote>\n"
                "The revised response only states verified facts.\n"
                '```json\n{"hallucination list": []}\n```'
            )

        # 2. Sub-query generation
        if "Search Query:" in prompt:
            return "Clara Vance alma mater university graduated located city"

        # 3. Revision generation (when only Hop 1 passage is available)
        if "Previous Draft Answer:" in prompt:
            return (
                "The passages state Clara Vance wrote 'Silent Horizon', "
                "but do not mention her alma mater.\nShort Answer: Insufficient information"
            )

        # 4. Initial answer generation
        if "McGill University, which is located in Montreal" in prompt:
            return (
                "Clara Vance wrote 'Silent Horizon' and graduated from McGill University in Montreal.\n"
                "Short Answer: Montreal"
            )
        # Hallucinates Boston when Hop 2 passage was not retrieved yet!
        return (
            "Clara Vance wrote 'Silent Horizon' and her alma mater is located in Boston.\n"
            "Short Answer: Boston"
        )


class TestRLSeekAndQA3(unittest.TestCase):
    def test_prompts_cot_vs_cot_seek(self) -> None:
        p_cot = build_rlseek_prompt("QA", "passage 1: hello", "world", question="q?", mode="cot")
        p_seek = build_rlseek_prompt("QA", "passage 1: hello", "world", question="q?", mode="cot_seek")
        self.assertNotIn("<quote>", p_cot)
        self.assertIn("<quote>...</quote>", p_seek)

    def test_suffix_automaton_and_quotation_penalty(self) -> None:
        source = "Bucharest has a humid continental climate. In summer, the average temperature is around 23 C."
        exact_quote = "In summer, the average temperature is around 23 C."
        self.assertEqual(longest_common_substring(exact_quote, source), len(exact_quote))

        good_cot = (
            f"## Step 1: Check climate.\n<quote>{exact_quote}</quote>\nSupported.\n"
            '```json\n{"hallucination list": []}\n```'
        )
        stats_good = calculate_quotation_penalty(good_cot, source)
        self.assertEqual(stats_good["is_valid_quote_set"], 1.0)
        self.assertAlmostEqual(stats_good["penalty"], 0.0, places=5)

        # Missing quote in Step 2 -> invalid quotation set -> fixed 0.5 penalty
        bad_cot = (
            f"## Step 1: Check 1.\n<quote>{exact_quote}</quote>\n"
            "## Step 2: Check 2 without quote tag.\n"
            '```json\n{"hallucination list": []}\n```'
        )
        stats_bad = calculate_quotation_penalty(bad_cot, source)
        self.assertEqual(stats_bad["is_valid_quote_set"], 0.0)
        self.assertEqual(stats_bad["penalty"], 0.5)

    def test_rlseek_reward_and_trl_wrapper(self) -> None:
        ref = "passage 1: Anne Frank died of typhus in Bergen-Belsen."
        resp = "Anne Frank died of typhus in Bergen-Belsen in April 1946."
        gt = json.dumps([{"start": 43, "end": 56, "text": "in April 1946"}])

        sol = (
            "## Step 1: Verify time of death.\n"
            "<quote>Anne Frank died of typhus in Bergen-Belsen.</quote>\n"
            "The year April 1946 is not mentioned.\n"
            '```json\n{"hallucination list": ["in April 1946"]}\n```'
        )
        res = compute_rlseek_score(sol, gt, resp, ref, add_penalty=True)
        self.assertGreater(res["span_f1"], 0.99)
        self.assertAlmostEqual(res["penalty"], 0.0, places=5)
        self.assertGreater(res["score"], 0.99)

        fn = make_trl_reward_funcs(add_penalty=True)[0]
        scores = fn(
            completions=[[{"role": "assistant", "content": sol}]],
            ground_truth=[gt],
            response_text=[resp],
            reference_text=[ref],
        )
        self.assertEqual(len(scores), 1)
        self.assertGreater(scores[0], 0.99)

    def test_evaluate_predictions(self) -> None:
        records = [
            {
                "task_type": "QA",
                "reference_text": "passage 1: Bob Dylan wrote He Was a Friend of Mine.",
                "response_text": "Bob Dylan wrote He Was a Friend of Mine in 1999.",
                "ground_truth": json.dumps([{"start": 40, "end": 47, "text": "in 1999"}]),
                "model_output": (
                    "## Step 1: check year.\n<quote>Bob Dylan wrote He Was a Friend of Mine.</quote>\n"
                    '```json\n{"hallucination list": ["in 1999"]}\n```'
                ),
            }
        ]
        rep = evaluate_predictions(records)
        self.assertEqual(rep["sample_level_overall"]["f1"], 100.0)
        self.assertEqual(rep["span_level_micro_overall"]["f1"], 100.0)
        self.assertEqual(rep["quotation_behavior"]["valid_quote_set_pct"], 100.0)

    def test_qa3_three_configurations_end_to_end(self) -> None:
        corpus = [
            DocumentChunk("d1", "Silent Horizon", "'Silent Horizon' is a novel written by author Clara Vance in 2018."),
            DocumentChunk(
                "d2",
                "Silent Horizon Reception",
                "The author of 'Silent Horizon' won several literary prizes for the book.",
            ),
            DocumentChunk(
                "d3",
                "Clara Vance Biography",
                "Clara Vance graduated from McGill University, which is located in Montreal.",
            ),
        ]
        samples = [
            {
                "id": "q1",
                "question": "Where is the alma mater of the author of 'Silent Horizon'?",
                "answer": "Montreal",
                "supporting_titles": ["Silent Horizon", "Clara Vance Biography"],
                "local_corpus": corpus,
            }
        ]
        engine = MockMultiHopEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            # top_k=2 retrieves d1 & d2 first (missing d3 about Clara Vance's university!)
            summary, _ = run_qa3_benchmark(
                samples=samples,
                shared_corpus=corpus,
                engine=engine,
                retriever_type="bm25",
                top_k=2,
                per_round_k=1,
                max_rounds=3,
                output_dir=tmpdir,
            )

            # 1. Standard RAG guesses Boston -> EM = 0%, Hallucination Rate = 100%
            self.assertEqual(summary["standard_rag"]["answer_em_pct"], 0.0)
            self.assertEqual(summary["standard_rag"]["hallucination_rate_pct"], 100.0)

            # 2. RAG + Verifier catches Boston hallucination and abstains -> Hallucination Rate = 0%, EM = 0%
            self.assertEqual(summary["rag_verifier"]["hallucination_rate_pct"], 0.0)
            self.assertEqual(summary["rag_verifier"]["avg_retrieval_rounds"], 1.0)

            # 3. Iterative RAG + Verifier detects missing evidence, retrieves d3 in Round 2, answers Montreal -> EM = 100%!
            self.assertEqual(summary["iterative_rag_verifier"]["answer_em_pct"], 100.0)
            self.assertEqual(summary["iterative_rag_verifier"]["hallucination_rate_pct"], 0.0)
            self.assertEqual(summary["iterative_rag_verifier"]["supporting_passage_recall_pct"], 100.0)
            self.assertEqual(summary["iterative_rag_verifier"]["avg_retrieval_rounds"], 2.0)

    def test_sufficiency_aware_triggers_round2_on_abstention(self) -> None:
        from src.qa3.pipeline import QA3RAGSystem
        from src.qa3.retriever import BM25Retriever
        from src.qa3.verifier import RLSeekVerifier, is_abstention_answer

        self.assertTrue(is_abstention_answer("Passage 1 does not state the city.\nShort Answer: Insufficient information"))
        self.assertFalse(is_abstention_answer("She graduated from McGill University.\nShort Answer: Montreal"))

        class MockAbstainingEngine(BaseLLMEngine):
            def generate_chat(self, messages, use_verifier_adapter=False, max_new_tokens=512, temperature=0.2):
                content = messages[-1]["content"]
                if use_verifier_adapter:
                    # Honest abstention contains 0 hallucinated spans -> vanilla RLSeek outputs []
                    return (
                        "## Step 1: check answer.\n"
                        "<quote>'Silent Horizon' is a novel written by author Clara Vance in 2018.</quote>\n"
                        "No hallucination.\n```json\n{\"hallucination list\": []}\n```"
                    )
                if "Search Query:" in content:
                    return "Clara Vance university biography Montreal"
                if "McGill University" in content:
                    return "Clara Vance graduated from McGill University in Montreal.\nShort Answer: Montreal"
                return "Passage 1 names Clara Vance as author, but city is missing.\nShort Answer: Insufficient information"

        corpus = [
            DocumentChunk("d1", "Silent Horizon", "'Silent Horizon' is a novel written by author Clara Vance in 2018."),
            DocumentChunk("d2", "Silent Horizon Reception", "The author won several literary prizes."),
            DocumentChunk("d3", "Clara Vance Biography", "Clara Vance graduated from McGill University, located in Montreal."),
        ]
        q = "Where is the alma mater of the author of 'Silent Horizon'?"
        retriever = BM25Retriever(corpus)
        engine = MockAbstainingEngine()
        verifier = RLSeekVerifier(engine=engine)

        # Vanilla RLSeek stops at round 1 because abstention has 0 hallucinated spans
        sys_vanilla = QA3RAGSystem(retriever=retriever, engine=engine, verifier=verifier, sufficiency_aware=False)
        res_van = sys_vanilla.run_iterative_rag_with_verifier(q, top_k=2, per_round_k=1, max_rounds=3)
        self.assertEqual(res_van["retrieval_rounds"], 1)
        self.assertIn("Insufficient information", res_van["final_answer"])

        # Sufficiency-Aware RLSeek marks honest abstention as 'insufficient' -> retrieves d3 in Round 2 -> answers Montreal!
        sys_suff = QA3RAGSystem(retriever=retriever, engine=engine, verifier=verifier, sufficiency_aware=True)
        res_suff = sys_suff.run_iterative_rag_with_verifier(q, top_k=2, per_round_k=1, max_rounds=3)
        self.assertEqual(res_suff["retrieval_rounds"], 2)
        self.assertIn("Montreal", res_suff["final_answer"])
        self.assertEqual(res_suff["trace"][0]["verifier_status"], "insufficient")
        self.assertTrue(res_suff["trace"][0]["is_abstention"])


if __name__ == "__main__":
    unittest.main()
