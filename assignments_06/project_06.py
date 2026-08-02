"""Week 6 mini-project: Groundwork Coffee Co. Q&A assistant."""

import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex


# --- Step 1: Setup ---

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DOCS_DIR = (
    REPOSITORY_ROOT
    / "lessons"
    / "06_AI_augmentation"
    / "resources"
    / "groundwork_docs"
)


def print_source_details(source_node, heading):
    """Print only the source details requested by the assignment."""
    file_name = source_node.node.metadata.get("file_name", "Unknown document")
    score = source_node.score
    score_text = "Not available" if score is None else f"{score:.4f}"
    chunk_preview = source_node.node.get_content()[:200]

    print(heading)
    print(f"Document name: {file_name}")
    print(f"Similarity score: {score_text}")
    print(f"Chunk text (first 200 characters): {chunk_preview}")


def main():
    """Build the RAG pipeline and run the required questions."""
    # Prefer an assignment-local .env as the course directions suggest, but also
    # support the repository-level .env used by this checkout. Both paths are
    # anchored to this file, so the script works from any current directory.
    assignment_env = SCRIPT_DIR / ".env"
    repository_env = REPOSITORY_ROOT / ".env"
    env_path = assignment_env if assignment_env.exists() else repository_env
    load_dotenv(dotenv_path=env_path)

    if os.getenv("OPENAI_API_KEY"):
        print("API key loaded successfully.")
    else:
        raise RuntimeError(
            f"OPENAI_API_KEY was not found. Add it to {assignment_env} "
            f"or {repository_env}."
        )

    assert DOCS_DIR.is_dir(), f"Document directory not found: {DOCS_DIR}"

    # --- Step 2: Load the Documents ---

    documents = SimpleDirectoryReader(
        input_dir=str(DOCS_DIR),
        required_exts=[".txt"],
    ).load_data()

    print(f"\nDocuments loaded: {len(documents)}")
    for document in documents:
        print(f"File name: {document.metadata.get('file_name', 'Unknown document')}")

    # --- Step 3: Build the Index and Query Engine ---

    # LlamaIndex performs chunking, embedding, and in-memory vector indexing in
    # this one call. The query engine then retrieves the three closest chunks.
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(similarity_top_k=3)
    print("\nIndex built successfully. Ready to answer questions.")

    # --- Step 4: Query the Assistant ---

    questions = [
        "What are Groundwork's hours on weekends?",
        "Do you offer any dairy-free milk options?",
        "How does the loyalty program work?",
        "How did Groundwork Coffee get started?",
        "Do you offer catering or wholesale orders?",
    ]

    for question in questions:
        response = query_engine.query(question)

        print(f"\nQuestion: {question}")
        print(f"Answer: {response}")
        if response.source_nodes:
            print_source_details(
                response.source_nodes[0],
                "Top retrieved source:",
            )
        else:
            print("Top retrieved source: No source node was returned.")

    # Step 4 reflection:
    # The answers are confident and accurate when checked against the source
    # files: faq.txt states the weekend hours and loyalty rules, menu.txt lists
    # three dairy-free milk choices, our_story.txt explains the 2018 founding,
    # and wholesale_catering.txt answers both parts of the final question. I was
    # mildly surprised that the dairy-free question can also retrieve
    # seasonal_specials.txt, but that is a reasonable semantic match because it
    # contains several drinks explicitly labeled dairy-free. The source preview
    # and score are important checks; confident tone by itself is not evidence.

    # --- Step 5: Find a Failure ---

    failure_question = (
        "Which Groundwork location earned the most revenue last year, and what "
        "percentage of that revenue came from catering?"
    )
    failure_response = query_engine.query(failure_question)

    print(f"\nFailure question: {failure_question}")
    print(f"Full response: {failure_response}")
    for source_number, source_node in enumerate(
        failure_response.source_nodes,
        start=1,
    ):
        print_source_details(
            source_node,
            f"Retrieved source {source_number}:",
        )

    # Step 5 reflection:
    # I chose a location-by-location revenue question because no Groundwork file
    # contains sales totals or catering percentages. The retriever still returns
    # three nearest chunks: words such as "location" and "catering" are present,
    # but none of those chunks can supply the requested numbers. In other words,
    # retrieval fails by returning related-but-insufficient evidence rather than
    # by returning nothing. The responsible response is to say that the provided
    # context cannot answer the question. If the model gives a location or a
    # percentage anyway, it has guessed, and a confident tone would make that
    # hallucination more dangerous. Even a cautious tone does not prove accuracy,
    # so users should verify the source text. I would improve the system by adding
    # current sales reports, attaching dates and document types as metadata,
    # applying a minimum similarity threshold, and instructing the model to say
    # explicitly when the retrieved evidence is insufficient.


if __name__ == "__main__":
    main()


# --- Step 6: Reflection ---
#
# 1. The core LlamaIndex pipeline took three executable lines: load the files,
#    build the VectorStoreIndex, and create the query engine. More specifically,
#    chunking, embedding, and indexing were handled by the single
#    VectorStoreIndex.from_documents(...) line. A framework removes a large
#    amount of plumbing and provides consistent components, although developers
#    still need to understand and test the defaults hidden behind that short API.
#
# 2. A useful non-coffee example would be an employee-policy assistant for a
#    large nonprofit. Staff could ask about leave, reimbursements, benefits, or
#    safety procedures and receive an answer grounded in the latest approved
#    handbook and policy documents, while source chunks make verification easier.
#
# 3. RAG cannot make a false, outdated, incomplete, or internally contradictory
#    source document true. Retrieval may find exactly the intended passage and
#    the model may faithfully repeat it, yet the final answer can still be wrong.
