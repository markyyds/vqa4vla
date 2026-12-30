"""Shared serialization contract for embodied VQA training records."""

ANSWER_INSTRUCTION = (
    "Use the model's thinking mode to reason from the visual evidence. "
    "Then put exactly the required final value inside <answer></answer>. "
    "Put no explanation or extra fields inside the answer tags."
)


def training_prompt(content):
    if "<answer>" not in content:
        content += "\n" + ANSWER_INSTRUCTION
    return content
