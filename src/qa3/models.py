"""
LLM Engine abstraction for QA3:
Allows sharing a single `Qwen/Qwen2.5-7B-Instruct` base model in VRAM on Kaggle 2x T4:
- Generator & Query-Reformulator calls run with LoRA disabled (`base` Qwen2.5-7B-Instruct).
- Verifier calls run with the trained **RLSeek-7B-QLoRA** adapter enabled!
This saves ~15GB VRAM so the entire Iterative RAG + Verifier pipeline runs fast on Kaggle Free.
"""

from contextlib import nullcontext
from typing import Dict, List, Optional


class BaseLLMEngine:
    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        use_verifier_adapter: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        raise NotImplementedError


class HuggingFaceQwenEngine(BaseLLMEngine):
    """Shared Qwen2.5-7B-Instruct engine with optional PEFT LoRA adapter for RLSeek verification."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        verifier_adapter_path: Optional[str] = None,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_cfg,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="sdpa",
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation="sdpa",
            )

        self.has_peft_adapter = False
        if verifier_adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, verifier_adapter_path)
            self.has_peft_adapter = True
        else:
            self.model = base_model

        self.model.eval()

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        use_verifier_adapter: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt", truncation=True, max_length=3072).to(
            self.model.device
        )

        # If we have a PEFT adapter loaded, disable it for generator/query-rewriter calls
        # and enable it specifically for RLSeek Verifier calls!
        if self.has_peft_adapter and not use_verifier_adapter:
            adapter_ctx = self.model.disable_adapter()
        else:
            adapter_ctx = nullcontext()

        do_sample = temperature > 1e-4
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=0.95, top_k=20)

        with self._torch.inference_mode(), adapter_ctx:
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()
