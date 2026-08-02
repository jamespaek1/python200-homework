"""Week 6 warmup exercises: retrieval-augmented generation."""

import os
import string
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


# Resolve resources from this file instead of relying on the current directory.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PDF_DIR = (
    REPO_ROOT
    / "lessons"
    / "06_AI_augmentation"
    / "resources"
    / "brightleaf_pdfs"
)

# Prefer an assignment-local .env, but also support the repository-root .env.
dotenv_loaded = False
for dotenv_path in (SCRIPT_DIR / ".env", REPO_ROOT / ".env"):
    if dotenv_path.is_file():
        file_loaded = load_dotenv(dotenv_path=dotenv_path, override=False)
        dotenv_loaded = file_loaded or dotenv_loaded

if dotenv_loaded and os.getenv("OPENAI_API_KEY"):
    print("API key loaded successfully.")
else:
    print("Warning: could not load API key. Check your .env file.")


# --- RAG Concepts ---

# Concepts Q1
# Scenario A: RAG is the best fit. The legal team can retrieve current passages
# from a large private library, and quarterly updates only require re-indexing the
# changed PDFs instead of retraining a model.
#
# Scenario B: Fine-tuning is the best fit. The 3,000 approved examples can teach
# the model a consistent, unusual brand voice that is difficult to describe fully
# in every prompt.
#
# Scenario C: Prompt engineering is the best fit. A two-page, one-time report is
# small enough to put directly in the prompt, so building an index or fine-tuning
# a model would add unnecessary work.


# Concepts Q2
# A confidently wrong answer is more harmful because its certain tone makes a
# user less likely to verify it. For example, a medical assistant could invent a
# medication dose and state it authoritatively; a patient who trusts that tone
# could take an unsafe amount. "I am not sure" makes the uncertainty visible and
# gives the user a reason to consult a reliable source before acting.


# Concepts Q3
# Correct RAG pipeline order:
# 1. Extract text from source documents - turn the source files into usable text.
# 2. Split text into chunks - divide long text into focused, retrievable pieces.
# 3. Convert text chunks into embeddings - represent each chunk's meaning as a
#    vector and store the vectors in an index.
# 4. Receive the user's query - accept the question the system needs to answer.
# 5. Embed the user's query - convert the question into the same vector space.
# 6. Retrieve the most relevant chunks - compare vectors and select the chunks
#    whose meanings are closest to the query.
# 7. Inject retrieved chunks into the prompt - give the selected evidence and
#    the question to the language model.
# 8. Generate a response from the LLM - answer using the supplied evidence.


# --- Keyword RAG ---

def simple_keyword_retrieval(query, documents, verbose=True):
    """Return the document with the greatest positive keyword overlap."""
    stopwords = {
        "a", "an", "the", "and", "or", "in", "on", "of", "for", "to", "is",
        "are", "was", "were", "by", "with", "at", "from", "that", "this",
        "as", "be", "it", "its", "their", "they", "we", "you", "our",
    }
    translator = str.maketrans("", "", string.punctuation)

    query_words = {
        word.translate(translator)
        for word in query.lower().split()
        if word not in stopwords
    }
    if verbose:
        print(f"\nQuery tokens (filtered): {sorted(query_words)}")

    scores = []
    for name, content in documents.items():
        content_words = {
            word.translate(translator)
            for word in content.lower().split()
            if word not in stopwords
        }
        overlap = query_words & content_words
        score = len(overlap)
        scores.append((score, name, content))
        if verbose:
            print(f"[{name}] overlap={score} -> {sorted(overlap)}")

    scores.sort(reverse=True)
    best = next(
        ((name, content) for score, name, content in scores if score > 0),
        None,
    )
    if best:
        if verbose:
            print(f"\nSelected best match: {best[0]}")
        return [best]

    if verbose:
        print("\nNo overlapping keywords found.")
    return [("None found", "No relevant content.")]


COFFEE_DOCUMENTS = {
    "menu.txt": (
        "We serve espresso, lattes, cappuccinos, and cold brew. Pastries include "
        "croissants and muffins baked fresh daily. Oat milk and almond milk are "
        "available."
    ),
    "hours.txt": (
        "We are open Monday through Friday from 7am to 7pm. On weekends we open "
        "at 8am and close at 5pm. We are closed on Thanksgiving and Christmas Day."
    ),
    "hiring.txt": (
        "We are currently hiring baristas and shift supervisors. Send your resume "
        "to jobs@groundworkcoffee.com."
    ),
    "loyalty.txt": (
        "Join our loyalty program to earn one point per dollar spent. Redeem 100 "
        "points for a free drink of your choice."
    ),
}


def run_keyword_questions():
    """Run and print all three keyword-retrieval exercises."""
    # Keyword Q1
    print("\n--- Keyword Question 1 ---")
    query = "What are your hours on weekends?"
    result = simple_keyword_retrieval(query, COFFEE_DOCUMENTS, verbose=True)
    print(f"Selected document: {result[0][0]}")

    # The function selects loyalty.txt. hours.txt matches "weekends," while
    # hiring.txt and loyalty.txt each match the weak word "your," so all three
    # score 1. Because the tuples are sorted in reverse order, loyalty.txt wins the
    # alphabetical tie-break. This exposes two limitations: the stopword list is
    # incomplete, and the tie-break is unrelated to meaning.

    # Keyword Q2
    print("\n--- Keyword Question 2 ---")
    query = "Do you have anything without caffeine?"
    result = simple_keyword_retrieval(query, COFFEE_DOCUMENTS, verbose=True)
    print(f"Selected document: {result[0][0]}")

    # The result is "None found," so keyword RAG does not retrieve menu.txt even
    # though it is the best document for a food-and-drink question. The wording in
    # the menu never uses "caffeine" or the other query terms. Semantic retrieval
    # would do better because it can compare meaning and connect caffeine with the
    # listed coffee drinks instead of requiring an exact word match. The evidence
    # still does not explicitly promise a decaf drink, so a grounded answer should
    # say that the menu does not provide enough information to confirm one.

    # Keyword Q3
    # Prediction before running: I predict loyalty.txt based on meaning because
    # "sign up" suggests joining and "rewards" suggests a loyalty program.
    print("\n--- Keyword Question 3 ---")
    query = "How do I sign up for rewards?"
    result = simple_keyword_retrieval(query, COFFEE_DOCUMENTS, verbose=True)
    print(f"Selected document: {result[0][0]}")

    # My prediction was incorrect: the function returns "None found." None of the
    # filtered query words appears exactly in loyalty.txt, even though "sign up"
    # and "rewards" are semantically related to "join" and "loyalty." This is the
    # brittleness that semantic retrieval is designed to address.


# --- Semantic RAG Concepts ---

# Semantic Q1
# 1. A vector embedding is a list of numbers that places a piece of text in a
#    mathematical meaning-space. Texts with related meanings are located near one
#    another even if they use different vocabulary.
# 2. The chunk scoring 0.85 is more relevant than the one scoring 0.30. The higher
#    cosine similarity means its embedding points in a much more similar direction
#    to the query embedding, so their meanings are more closely related.
# 3. Semantic search compares learned representations of meaning, not literal word
#    overlap. It can therefore connect expressions such as "rewards" and "loyalty
#    program" even though the two pieces of text share no exact search term.


# Semantic Q2
# | Feature                 | Keyword RAG                    | Semantic RAG                    |
# |-------------------------|--------------------------------|---------------------------------|
# | What is compared?       | Exact word overlap             | Query and chunk embeddings      |
# | What is retrieved?      | Full document                  | Most relevant text chunks       |
# | Can it handle synonyms? | No                             | Yes                             |
# | Storage format          | Plain text dictionary          | Vector store/index of embeddings|
# | Relevance score         | Overlapping-keyword count      | Cosine similarity               |


# --- LlamaIndex ---

def format_score(score):
    """Format a LlamaIndex similarity score without assuming it is non-null."""
    return "N/A" if score is None else f"{score:.4f}"


def print_response_with_sources(question, response, snippet_length=150):
    """Print a question, response, and every retrieved source node."""
    print(f"Question: {question}")
    print(f"Answer: {response}")
    for position, node_with_score in enumerate(response.source_nodes, start=1):
        chunk_text = node_with_score.node.get_content()
        displayed_text = (
            chunk_text[:snippet_length]
            if snippet_length is not None
            else chunk_text
        )
        displayed_text = displayed_text.replace("\n", " ")
        print(
            f"Source {position} similarity score: "
            f"{format_score(node_with_score.score)}"
        )
        if snippet_length is None:
            print(f"Source {position} full chunk text: {displayed_text}")
        else:
            print(
                f"Source {position} text (first {snippet_length} characters): "
                f"{displayed_text}"
            )


def print_response_and_scores(question, response):
    """Print a question, response, and source scores for a top-k comparison."""
    print(f"Question: {question}")
    print(f"Answer: {response}")
    for position, node_with_score in enumerate(response.source_nodes, start=1):
        print(
            f"Source {position} similarity score: "
            f"{format_score(node_with_score.score)}"
        )


def evaluate_response_set(label, query, response, evaluators):
    """Evaluate and print faithfulness and relevancy for one RAG response."""
    faithfulness_evaluator, relevancy_evaluator = evaluators
    faithfulness_result = faithfulness_evaluator.evaluate_response(
        query=query,
        response=response,
    )
    relevancy_result = relevancy_evaluator.evaluate_response(
        query=query,
        response=response,
    )
    print(f"\n{label}")
    print(f"Question: {query}")
    print(f"Faithfulness score: {faithfulness_result.score}")
    print(f"Relevancy score: {relevancy_result.score}")
    return faithfulness_result.score, relevancy_result.score


def run_llamaindex_questions():
    """Build one in-memory Brightleaf index and run LlamaIndex Q1-Q4."""
    assert PDF_DIR.is_dir(), f"Brightleaf PDF directory not found: {PDF_DIR}"

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Add it to assignments_06/.env or the "
            "repository-root .env before running the LlamaIndex exercises."
        )

    # Use explicit course models rather than relying on version-dependent defaults.
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.2)

    documents = SimpleDirectoryReader(input_dir=str(PDF_DIR)).load_data()
    print(f"\nLoaded {len(documents)} Brightleaf document page(s).")
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(similarity_top_k=3)
    print(f"Index type: {type(index._vector_store).__name__}")

    # LlamaIndex Q1
    print("\n--- LlamaIndex Question 1 ---")
    questions = [
        "What employee benefits does BrightLeaf offer?",
        "What are BrightLeaf's security policies?",
    ]
    q1_responses = {}
    for question in questions:
        response = query_engine.query(question)
        q1_responses[question] = response
        print()
        print_response_with_sources(question, response, snippet_length=150)

    # Employee-benefits reflection: The benefits chunk is directly relevant and
    # contains concrete health, retirement, leave, flexibility, and development
    # details, so a grounded response should sound confident and specific. Because
    # top_k=3 retrieves three nodes from a six-document collection, lower-ranked
    # chunks from unrelated company documents may also appear unexpectedly.
    #
    # Security-policy reflection: The security chunk is directly relevant and has
    # specific controls such as MFA, encryption, incident response, training, and
    # access governance, so the response should be direct rather than uncertain.
    # As above, the second and third nodes may be only loosely related; their
    # presence shows that a requested top-k is a count, not a relevance guarantee.

    # LlamaIndex Q2
    print("\n--- LlamaIndex Question 2 ---")
    comparison_question = questions[0]
    comparison_answers = {}
    for top_k in (1, 5):
        comparison_engine = index.as_query_engine(similarity_top_k=top_k)
        comparison_response = comparison_engine.query(comparison_question)
        comparison_answers[top_k] = str(comparison_response)
        print(f"\nsimilarity_top_k={top_k}")
        print_response_and_scores(comparison_question, comparison_response)

    if comparison_answers[1] == comparison_answers[5]:
        print("The response text did not change between top_k=1 and top_k=5.")
    else:
        print("The response text changed between top_k=1 and top_k=5.")

    # The comparison printed above records whether this run's wording changed. The
    # top-1 run gives the model the most focused benefits evidence, while the top-5
    # run supplies broader context and may still preserve the same core facts. More
    # context is not always better: weakly related chunks consume tokens and can
    # distract the generator, so top_k should be evaluated rather than maximized.

    # LlamaIndex Q3
    print("\n--- LlamaIndex Question 3 ---")
    difficult_question = (
        "Does BrightLeaf provide employee pet insurance and commuter benefits?"
    )
    difficult_response = query_engine.query(difficult_question)
    print_response_with_sources(
        difficult_question,
        difficult_response,
        snippet_length=None,
    )

    # I expected this query to be difficult because neither pet insurance nor a
    # commuter benefit appears in the Brightleaf documents. The retrieval shown
    # above can still return the semantically adjacent employee-benefits chunk and
    # weaker chunks, but those sources do not establish either requested benefit.
    # A grounded generator should say the context does not specify them; if it
    # guesses, that is a generation failure. I would add an evidence-only system
    # prompt, a minimum similarity threshold, citations, and a fallback response
    # such as "I could not find that in the documents" for unsupported questions.

    # LlamaIndex Q4
    print("\n--- LlamaIndex Question 4 ---")
    judge_llm = OpenAI(model="gpt-4o-mini", temperature=0.2)
    evaluators = (
        FaithfulnessEvaluator(llm=judge_llm),
        RelevancyEvaluator(llm=judge_llm),
    )

    benefits_question = questions[0]
    benefits_scores = evaluate_response_set(
        "In-scope benefits query",
        benefits_question,
        q1_responses[benefits_question],
        evaluators,
    )
    difficult_scores = evaluate_response_set(
        "Out-of-scope benefits query",
        difficult_question,
        difficult_response,
        evaluators,
    )

    if benefits_scores == difficult_scores:
        print("The evaluator scores did not change between the two queries.")
    else:
        print("The evaluator scores changed between the two queries.")

    # A faithfulness score of 1.0 means the judge found the response's claims
    # supported by the retrieved context; 0.0 means it found at least one claim
    # unsupported. Relevancy asks whether the response addresses the user's query
    # using the retrieved context, whereas faithfulness asks whether its claims are
    # grounded in that context. The program prints whether this run's two score
    # pairs changed. The out-of-scope query may lower relevancy because the corpus
    # cannot answer it, while its faithfulness can remain 1.0 if the model honestly
    # says the information is absent.
    #
    # "LLM-as-a-judge" sends the query, response, and context to a separate model
    # that applies a scoring rubric. It is useful because natural-language answers
    # can be correct in many different wordings, so exact string matching or a
    # simple numerical accuracy calculation cannot reliably assess them. Human
    # review and evaluation across many representative queries are still needed.


def main():
    """Run every required Week 6 warmup exercise."""
    run_keyword_questions()
    run_llamaindex_questions()


if __name__ == "__main__":
    main()
