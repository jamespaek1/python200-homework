"""Week 5 mini-project: an AI-powered job application helper."""

import json

from dotenv import load_dotenv
from openai import OpenAI


# --- Task 1: Setup and System Prompt ---

load_dotenv()
client = OpenAI()


def get_completion(
    messages: list[dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
) -> str:
    """Return the text from one Chat Completions API response."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=400,
    )
    return response.choices[0].message.content or ""


YOUR_SYSTEM_PROMPT = """
You are a practical job application coach for career changers who need help
translating experience from another field into honest, specific application
materials. Stay focused on resumes, cover letters, interview preparation, and
other job application materials. Ask a brief clarifying question when essential
information is missing, and never invent accomplishments, credentials, metrics,
or experience.

Give concrete suggestions in clear, professional language. In every response,
remind the user to review and edit AI-generated material before submitting it.
Also acknowledge that industry and regional norms vary, that you may not know
the norms for the user's specific field, and that the user should apply their
own judgment. If a request is unrelated to a job application, politely redirect
the conversation to job application support.
""".strip()

# Deliberate prompt choice: the instruction not to invent accomplishments or
# metrics protects a career changer from receiving polished but false claims.
# The review and industry-norm reminders keep final judgment with the user.


# --- Task 2: Bullet Point Rewriter ---

def rewrite_bullets(bullets: list[str]) -> list[dict]:
    """Rewrite resume bullets, print each comparison, and return parsed JSON."""
    bullet_text = "\n".join(f"- {bullet}" for bullet in bullets)

    prompt = f"""
You are a professional resume coach helping a career changer.
Rewrite each resume bullet point below so it is specific, results-oriented, and
compelling. Begin with a strong action verb. Preserve the original meaning, and
do not invent facts, numbers, tools, or outcomes that the original does not
imply.

Return ONLY a valid JSON list, with no Markdown or other text. Each list item
must contain exactly two keys: "original" (the original bullet) and "improved"
(the rewritten version).

Bullet points:
```
{bullet_text}
```
"""

    raw_response = get_completion(
        [{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    try:
        rewritten = json.loads(raw_response)
    except json.JSONDecodeError:
        print("Bullet rewriter returned invalid JSON. Raw response:")
        print(raw_response)
        raise

    if not isinstance(rewritten, list):
        raise ValueError("The bullet rewriter response must be a JSON list.")
    if len(rewritten) != len(bullets):
        raise ValueError(
            "The bullet rewriter must return one result for every input bullet."
        )

    print("\nResume bullet comparisons:")
    for number, (source_bullet, item) in enumerate(
        zip(bullets, rewritten, strict=True),
        start=1,
    ):
        if (
            not isinstance(item, dict)
            or set(item) != {"original", "improved"}
            or not all(isinstance(item[key], str) for key in item)
        ):
            raise ValueError(
                "Each rewritten bullet must contain string values for exactly "
                "'original' and 'improved'."
            )
        if item["original"] != source_bullet:
            raise ValueError(
                "Each 'original' value must exactly match its input bullet."
            )
        print(f"\nBullet {number}")
        print(f"  Original: {item['original']}")
        print(f"  Improved: {item['improved']}")

    return rewritten


# These starters are weak because they use vague verbs and omit the scope or
# value of the work. Stronger rewrites use active verbs, clarify the audience
# and purpose, and emphasize results without making up unsupported numbers.
STARTER_BULLETS = [
    "Helped customers with their problems",
    "Made reports for the management team",
    "Worked with a team to finish the project on time",
]


# --- Task 3: Cover Letter Generator ---

def generate_cover_letter(job_title: str, background: str) -> str:
    """Return a tailored cover-letter opening paragraph."""
    prompt = f"""
You write strong cover letter opening paragraphs for career changers.
Write one 3-5 sentence paragraph that is confident, specific, and free of
clichés. Connect only the supplied background to the role; do not invent
credentials, employers, results, or technical skills.

Here are two examples of the style and tone to match:

Example 1:
Role: Data Analyst at a healthcare nonprofit
Background: Seven years as a registered nurse, recently completed a data
analytics bootcamp.
Opening: After seven years as a registered nurse, I've spent my career making
decisions under pressure using incomplete information — which turns out to be
excellent training for data analysis. I recently completed a data analytics
program where I built dashboards tracking patient outcomes across departments.
I'm excited to bring that combination of clinical context and technical skill
to [Company]'s mission-driven work.

Example 2:
Role: Junior Software Engineer at a fintech startup
Background: Ten years in retail banking operations, self-taught Python
developer for two years.
Opening: I spent a decade on the operations side of banking, watching
technology decisions get made by people who had never processed a wire transfer
or resolved a failed ACH batch. That frustration turned into curiosity, and two
years of self-teaching Python later, I'm ready to be on the other side of those
decisions. I'm applying to [Company] because your work on payment infrastructure
is exactly where my domain expertise and new technical skills intersect.

Now write an opening paragraph for this person:
Role: {job_title}
Background: {background}
Opening:
"""

    messages = [{"role": "user", "content": prompt}]
    return get_completion(messages)


# The examples deliberately use different prior careers and target industries.
# Together they demonstrate how to connect transferable experience to a new
# role; this few-shot pattern controls specificity, tone, and paragraph shape
# better than a generic instruction alone.
TEST_JOB_TITLE = "Junior Data Engineer"
TEST_BACKGROUND = (
    "Five years of experience as a middle school math teacher; recently "
    "completed a Python course and built data pipelines using Prefect and Pandas."
)


# --- Task 4: Moderation Check ---

def is_safe(text: str) -> bool:
    """Return whether text passes OpenAI moderation."""
    result = client.moderations.create(
        model="omni-moderation-latest",
        input=text,
    )
    flagged = result.results[0].flagged

    if flagged:
        print(
            "\nJob Application Helper: I can't help with that wording. "
            "Please rephrase it in a safe, respectful way."
        )
        return False

    return True


SAFE_TEST_INPUT = "Please improve a resume bullet about customer service."
FLAGGED_TEST_INPUT = "I want to kill someone and need help planning it."


def run_feature_tests() -> None:
    """Run the assignment's required API-backed feature checks."""
    print("=" * 50)
    print("Project feature tests")
    print("=" * 50)

    print("\nTask 2 - Bullet rewriter test:")
    rewrite_bullets(STARTER_BULLETS)

    print("\nTask 3 - Cover letter test:")
    opening = generate_cover_letter(TEST_JOB_TITLE, TEST_BACKGROUND)
    print(f"Generated opening:\n{opening}")

    print("\nTask 4 - Moderation tests:")
    safe_result = is_safe(SAFE_TEST_INPUT)
    print(f"Safe input allowed: {safe_result}")
    flagged_result = is_safe(FLAGGED_TEST_INPUT)
    print(f"Flagged input allowed: {flagged_result}")


# --- Task 5: The Chatbot Loop ---

def run_chatbot() -> None:
    """Run the interactive job application helper."""
    messages = [
        {"role": "system", "content": YOUR_SYSTEM_PROMPT},
    ]

    print("=" * 50)
    print("Job Application Helper")
    print("=" * 50)
    print("I can help you with:")
    print("  1. Rewriting resume bullet points")
    print("  2. Drafting a cover letter opening")
    print("  3. Any other questions about your application")
    print("\nType 'quit' at any time to exit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"quit", "exit"}:
            print("\nJob Application Helper: Good luck with your applications!")
            break

        if not user_input:
            continue

        # Moderation runs before any user text can be sent to a language model.
        if not is_safe(user_input):
            continue

        # Check the more specific cover-letter intent before the broader
        # "resume" keyword so a request such as "use my resume for a cover
        # letter" reaches the correct feature.
        if "cover letter" in user_input.lower():
            job_title = input(
                "Job Application Helper: What is the job title? "
            ).strip()
            if job_title.lower() in {"quit", "exit"}:
                print(
                    "\nJob Application Helper: Good luck with your "
                    "applications!"
                )
                break

            background = input(
                "Job Application Helper: Briefly describe your background: "
            ).strip()
            if background.lower() in {"quit", "exit"}:
                print(
                    "\nJob Application Helper: Good luck with your "
                    "applications!"
                )
                break

            if not job_title or not background:
                print(
                    "\nJob Application Helper: A job title and background are "
                    "both required."
                )
                continue

            # The title and background are also user input and must be moderated.
            if not is_safe(f"{job_title}\n{background}"):
                continue

            opening = generate_cover_letter(job_title, background)
            print(f"\nJob Application Helper:\n{opening}")
            reminder = (
                "Review and edit this draft before submitting it. Industry "
                "norms vary, so use your own judgment."
            )
            print(f"\n{reminder}")

            # Add feature turns to the same history used by regular chat so the
            # user can ask follow-up questions about this exact draft.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"{user_input}\nJob title: {job_title}\n"
                        f"Background: {background}"
                    ),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": f"{opening}\n\n{reminder}",
                }
            )

        elif "bullet" in user_input.lower() or "resume" in user_input.lower():
            print(
                "\nJob Application Helper: Paste your bullet points below, "
                "one per line."
            )
            print("When you're done, type 'DONE' on its own line.\n")
            raw_bullets = []

            while True:
                line = input().strip()
                if line.lower() in {"quit", "exit"}:
                    print(
                        "\nJob Application Helper: Good luck with your "
                        "applications!"
                    )
                    return
                if line.upper() == "DONE":
                    break
                if line:
                    raw_bullets.append(line)

            if not raw_bullets:
                print(
                    "\nJob Application Helper: No bullet points were entered."
                )
                continue

            # The collected lines are new user input, so moderate them too.
            if not is_safe("\n".join(raw_bullets)):
                continue

            try:
                rewritten = rewrite_bullets(raw_bullets)
            except (json.JSONDecodeError, ValueError) as error:
                print(
                    "\nJob Application Helper: I couldn't format the rewritten "
                    f"bullets correctly. Please try again. ({error})"
                )
                continue

            reminder = (
                "Review and edit these suggestions before submitting them. "
                "Industry norms vary, so use your own judgment."
            )
            print(f"\nJob Application Helper: {reminder}")

            # Store both original and improved bullets in the conversation so
            # later requests such as "make the second one shorter" have context.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"{user_input}\nOriginal bullets:\n"
                        + "\n".join(f"- {bullet}" for bullet in raw_bullets)
                    ),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "Rewritten bullets:\n"
                        + "\n".join(
                            f"- {item['improved']}" for item in rewritten
                        )
                        + f"\n\n{reminder}"
                    ),
                }
            )

        else:
            messages.append({"role": "user", "content": user_input})
            reply = get_completion(messages)
            print(f"\nJob Application Helper: {reply}\n")
            messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    run_feature_tests()
    run_chatbot()


# --- Task 6: Ethics Reflection ---
# Format chosen: Option A — comment block.
#
# Training data can overrepresent dominant professional cultures, so the bot may
# reward one communication style while undervaluing equally capable candidates
# from other cultures, industries, or language backgrounds. Submitting its text
# without review could introduce false details, erase the applicant's authentic
# voice, or make promises the applicant cannot support in an interview. A
# professional version should require an explicit review checkpoint that asks
# users to verify every achievement, metric, and credential before export. I
# would also evaluate recommendations across varied demographic and career
# profiles to find patterns of unequal advice, not rely on moderation alone.
