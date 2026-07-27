"""Week 5 warmup exercises: using and prompting large language models."""

import json

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
client = OpenAI()


# --- The Chat Completions API ---

# API Q1
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": (
                "What is one thing that makes Python a good language for beginners?"
            ),
        }
    ],
)

print("--- API Question 1 ---")
print("Response:", response.choices[0].message.content)
print("Model:", response.model)
print("Total tokens used:", response.usage.total_tokens)


# API Q2
prompt = "Suggest a creative name for a data engineering consultancy."
temperatures = [0, 0.7, 1.5]

print("\n--- API Question 2 ---")
for temperature in temperatures:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    print(
        f"Response with temperature {temperature}:",
        response.choices[0].message.content,
    )

# A temperature of 0 usually produces the most focused and predictable answer.
# As temperature rises, word choice and name ideas tend to become more varied and
# surprising. I would use temperature 0 when consistency and reproducibility matter.


# API Q3
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": (
                "Give me a one-sentence fun fact about pandas "
                "(the animal, not the library)."
            ),
        }
    ],
    n=3,
    temperature=1.0,
)

print("\n--- API Question 3 ---")
for choice_number, choice in enumerate(response.choices, start=1):
    print(f"Completion {choice_number}:", choice.message.content)


# API Q4
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain how neural networks work."}],
    max_tokens=15,
)

print("\n--- API Question 4 ---")
print("Response limited to 15 tokens:", response.choices[0].message.content)

# The response is cut short because max_tokens limits how many output tokens the
# model may generate. A real application can use this limit to control response
# length, latency, and cost, although a limit that is too small can truncate ideas.


# --- System Messages and Personas ---

# System Q1
patient_tutor_messages = [
    {
        "role": "system",
        "content": (
            "You are a patient, encouraging Python tutor. You always explain "
            "things simply and end with a word of encouragement."
        ),
    },
    {
        "role": "user",
        "content": "I don't understand what a list comprehension is.",
    },
]

patient_tutor_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=patient_tutor_messages,
)

dramatic_detective_messages = [
    {
        "role": "system",
        "content": (
            "You are a dramatic old-time detective. Explain Python ideas as "
            "short clues in a mystery and end by announcing that the case is closed."
        ),
    },
    {
        "role": "user",
        "content": "I don't understand what a list comprehension is.",
    },
]

dramatic_detective_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=dramatic_detective_messages,
)

print("\n--- System Question 1 ---")
print(
    "Patient Python tutor response:",
    patient_tutor_response.choices[0].message.content,
)
print(
    "Dramatic detective response:",
    dramatic_detective_response.choices[0].message.content,
)

# The factual topic stays the same, but the system message changes the voice,
# structure, vocabulary, and kind of closing encouragement used in the response.


# System Q2
conversation_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {
        "role": "user",
        "content": "My name is Jordan and I'm learning Python.",
    },
    {
        "role": "assistant",
        "content": (
            "Nice to meet you, Jordan! Python is a great choice. "
            "What would you like to work on?"
        ),
    },
    {"role": "user", "content": "Can you remind me what my name is?"},
]

conversation_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=conversation_messages,
)

print("\n--- System Question 2 ---")
print(
    "Conversation-memory response:",
    conversation_response.choices[0].message.content,
)

# The API itself does not remember Jordan. It can answer because Jordan's name is
# included in the complete message history sent with this single request.


# --- Prompt Engineering ---

reviews = [
    "The onboarding process was smooth and the team was welcoming.",
    "The software crashes constantly and support never responds.",
    "Great price, but the documentation is nearly impossible to follow.",
]


# Prompt Q1 — Zero-Shot
print("\n--- Prompt Question 1: Zero-Shot ---")
for review_number, review_text in enumerate(reviews, start=1):
    zero_shot_prompt = (
        "Classify the sentiment of this review as positive, negative, or mixed. "
        "Return only the sentiment label.\n"
        f'Review: "{review_text}"'
    )
    zero_shot_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": zero_shot_prompt}],
    )
    print(
        f"Review {review_number} sentiment:",
        zero_shot_response.choices[0].message.content,
    )


# Prompt Q2 — One-Shot
print("\n--- Prompt Question 2: One-Shot ---")
for review_number, review_text in enumerate(reviews, start=1):
    one_shot_prompt = f"""
Classify the sentiment of the review as positive, negative, or mixed.
Use the same output format as the example.

Example:
Review: "Fast shipping but the item arrived damaged."
Sentiment: mixed

Review: "{review_text}"
Sentiment:"""
    one_shot_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": one_shot_prompt}],
    )
    print(
        f"Review {review_number} sentiment:",
        one_shot_response.choices[0].message.content,
    )

# Compared with zero-shot prompting, the one-shot example makes the desired
# "Sentiment: label" format explicit, so the responses should be more consistent.


# Prompt Q3 — Few-Shot
print("\n--- Prompt Question 3: Few-Shot ---")
for review_number, review_text in enumerate(reviews, start=1):
    few_shot_prompt = f"""
Classify the sentiment of the review as positive, negative, or mixed.
Follow the examples and return the answer in the same format.

Example 1:
Review: "The setup was effortless and everything worked perfectly."
Sentiment: positive

Example 2:
Review: "The product arrived broken and customer service was unhelpful."
Sentiment: negative

Example 3:
Review: "The features are excellent, but the monthly price is too high."
Sentiment: mixed

Review: "{review_text}"
Sentiment:"""
    few_shot_response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": few_shot_prompt}],
    )
    print(
        f"Review {review_number} sentiment:",
        few_shot_response.choices[0].message.content,
    )

# Zero-shot is efficient when the task and labels are already clear. One-shot is
# useful when one example can establish the output format. Few-shot is best when
# several examples are needed to clarify category boundaries or tricky cases, but
# it uses more input tokens than the other approaches.


# Prompt Q4 — Chain of Thought
reasoning_prompt = """
Solve the following problem. Show your reasoning step by step, and then put the
result on a separate line labeled exactly "Final answer:".

A data engineer earns $85,000 per year. She gets a 12% raise, then 6 months later
takes a new job that pays $7,500 more per year than her post-raise salary.
What is her final annual salary?
"""

reasoning_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": reasoning_prompt}],
)

print("\n--- Prompt Question 4: Chain of Thought ---")
print("Full reasoning and final answer:")
print(reasoning_response.choices[0].message.content)

# Requesting step-by-step work encourages the model to separate the percentage
# calculation from the later addition. That decomposition can reduce skipped
# operations and makes it easier for a reader to inspect the calculation.


# Prompt Q5 — Structured Output
review = (
    "I've been using this tool for three months. It handles large datasets well, "
    "but the UI is clunky and the export options are limited."
)

structured_output_prompt = f"""
Analyze the review below. Return ONLY valid JSON with exactly these keys:
"sentiment", "confidence", and "reason".
"confidence" must be a float from 0 to 1, and "reason" must be one sentence.
Do not include Markdown fences or any text outside the JSON object.

Review: "{review}"
"""

structured_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": structured_output_prompt}],
)
raw_json_response = structured_response.choices[0].message.content

print("\n--- Prompt Question 5: Structured Output ---")
print("Raw JSON response:", raw_json_response)

try:
    parsed_review = json.loads(raw_json_response)
    print("Sentiment:", parsed_review["sentiment"])
    print("Confidence:", parsed_review["confidence"])
    print("Reason:", parsed_review["reason"])
except (json.JSONDecodeError, KeyError, TypeError) as error:
    print("JSON parsing error:", error)
    print("Raw response for debugging:", raw_json_response)


# Prompt Q6 — Delimiters
user_text = (
    "First boil a pot of water. Once boiling, add a handful of salt and the "
    "pasta. Cook for 8-10 minutes until al dente. Drain and toss with your "
    "sauce of choice."
)

delimiter_prompt = f"""
You will be given text inside triple backticks.
If it contains step-by-step instructions, rewrite them as a numbered list.
If it does not contain instructions, respond with exactly: "No steps provided."

```{user_text}```
"""

instructions_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": delimiter_prompt}],
)

non_instruction_text = (
    "The sun set behind the hills, and the still lake reflected the orange sky."
)
non_instruction_prompt = f"""
You will be given text inside triple backticks.
If it contains step-by-step instructions, rewrite them as a numbered list.
If it does not contain instructions, respond with exactly: "No steps provided."

```{non_instruction_text}```
"""

non_instruction_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": non_instruction_prompt}],
)
non_instruction_result = non_instruction_response.choices[0].message.content

print("\n--- Prompt Question 6: Delimiters ---")
print(
    "Instruction passage result:",
    instructions_response.choices[0].message.content,
)
print("Non-instruction passage result:", non_instruction_result)
print(
    'Exact "No steps provided." check:',
    "PASS"
    if non_instruction_result == "No steps provided."
    else "FAIL - inspect the response above",
)

# Delimiters clearly identify which text is data rather than an instruction to the
# model. This reduces ambiguity and helps prevent content inside the user-supplied
# text from accidentally being treated as part of the controlling prompt.


# --- Local Models with Ollama ---

# Ollama Q1
"""
Ollama output:
A large language model is an AI system that uses massive training data to
understand and generate human-like text, enabling it to comprehend context and
create new content. It processes vast amounts of text to develop deep
understanding and perform complex tasks like writing, answering questions, or
generating creative responses.
"""

ollama_comparison_prompt = (
    "Explain what a large language model is in two sentences."
)
openai_comparison_response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": ollama_comparison_prompt}],
)

print("\n--- Ollama Question 1 ---")
print(
    "OpenAI response:",
    openai_comparison_response.choices[0].message.content,
)

# The small local model gave a clear two-sentence definition, but it repeated the
# idea of learning from "massive" or "vast" text. The hosted response printed
# above can be compared for concision and detail when this script is run with an
# API key. One local-model advantage is that prompts can stay on the user's
# machine without a per-request API fee. One disadvantage is that the user must
# supply the hardware, storage, setup, and maintenance, and a small local model
# may be less capable than a hosted model.
