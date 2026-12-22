"""Generate grounded answers using the Qwen language model."""

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    """Generate answers using Qwen and retrieved context."""

    def __init__(self) -> None:
        """Load the model and its tokenizer."""
        name = "Qwen/Qwen3-0.6B"

        torch.set_num_threads(4)

        self.tokenizer: Any = AutoTokenizer.from_pretrained(name)

        self.model: Any = AutoModelForCausalLM.from_pretrained(
            name,
            device_map="auto",
            dtype=torch.float32,
        )

        self.model.eval()

    def generate(self, question: str, context: str) -> str:
        """Generate an answer from retrieved context."""
        if not question.strip():
            raise ValueError("Question must not be empty")

        if not context.strip():
            return "I don't know."

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a technical assistant specializing in vLLM.\n"
                    "Answer the question using the provided context.\n"
                    "Combine relevant information from multiple sources.\n"
                    "Explain technical concepts when "
                    "supported by the context.\n"
                    "If only partial information is available, provide "
                    "the supported part of the answer.\n"
                    "Do not invent facts or make unsupported claims.\n"
                    "If no relevant information is available, respond with: "
                    "'Insufficient context to answer the question.'\n"
                    "Be clear, concise, and technically accurate."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.model.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                use_cache=True,
            )

        answer: str = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )

        return answer.strip()
