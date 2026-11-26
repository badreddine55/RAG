from pydantic import ValidationError

from src.schemas import AnsweredQuestion, MinimalSource, UnansweredQuestion

# 1. Unanswered question: the ID is generated automatically
q1 = UnansweredQuestion(question="How does vLLM schedule requests?")
q2 = UnansweredQuestion(question="How does vLLM schedule requests?")
print("q1 id:", q1.question_id)
print("q2 id:", q2.question_id)
print("IDs different:", q1.question_id != q2.question_id)

# 2. You can provide your own ID
q3 = UnansweredQuestion(question_id="q1", question="Hello?")
print("custom id:", q3.question_id)

# 3. Answered question: inherits question fields, adds sources + answer
aq = AnsweredQuestion(
    question_id="q1",
    question="Where is LoRA documented?",
    sources=[
        MinimalSource(
            file_path="data/raw/vllm-0.10.1/docs/features/lora.md",
            first_character_index=0,
            last_character_index=500,
        )
    ],
    answer="In the LoRA feature documentation.",
)
print(aq.model_dump_json(indent=2))
print("is also an UnansweredQuestion:", isinstance(aq, UnansweredQuestion))