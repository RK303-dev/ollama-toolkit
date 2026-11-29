"""
Ollama Toolkit: a menu-driven program for a local Ollama server.

Features:
  1. Chatbot (streaming, remembers the conversation)
  2. Batch questions (each answered independently)
  3. Summarize a text file
  4. Structured JSON analysis of text
  5. Describe an image (gemma3 is multimodal)
  6. Ask questions about your own documents (RAG with embeddings)

Setup:
  pip install ollama
  ollama pull gemma3:4b
  ollama pull nomic-embed-text      # only needed for option 6
"""

import math
from pathlib import Path
from typing import Literal

from ollama import Client, ResponseError
from pydantic import BaseModel

HOST = "http://localhost:11434"
MODEL = "gemma3:4b"
EMBED_MODEL = "nomic-embed-text"

client = Client(host=HOST)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def ask(prompt: str, system: str | None = None, **options) -> str:
    """Send one independent prompt and return the full answer."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = client.chat(model=MODEL, messages=messages, options=options or None)
    return response["message"]["content"]


def check_setup() -> bool:
    """Make sure the server is running and the main model is installed."""
    try:
        installed = [m.model for m in client.list().models]
    except Exception as e:
        print(f"Could not reach Ollama at {HOST}: {e}")
        print("Start it with `ollama serve` (or open the Ollama app).")
        return False

    if MODEL not in installed:
        print(f"Model '{MODEL}' is not installed. Run: ollama pull {MODEL}")
        print(f"Installed models: {', '.join(installed) or 'none'}")
        return False
    return True


def read_text_file(path_str: str) -> str | None:
    path = Path(path_str.strip().strip('"'))
    if not path.is_file():
        print(f"File not found: {path}")
        return None
    return path.read_text(encoding="utf-8", errors="ignore")


# ----------------------------------------------------------------------
# 1. Chatbot with streaming and memory
# ----------------------------------------------------------------------
def chat_mode() -> None:
    print("\n--- Chatbot --- (type 'back' to return, 'reset' to clear memory)")
    system = input("Optional system prompt (Enter to skip): ").strip()
    history = [{"role": "system", "content": system}] if system else []

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"back", "exit", "quit"}:
            return
        if user_input.lower() == "reset":
            history = history[:1] if system else []
            print("(memory cleared)")
            continue
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        print("Model: ", end="", flush=True)

        reply = ""
        for chunk in client.chat(model=MODEL, messages=history, stream=True):
            piece = chunk["message"]["content"]
            reply += piece
            print(piece, end="", flush=True)
        print()

        history.append({"role": "assistant", "content": reply})


# ----------------------------------------------------------------------
# 2. Batch questions
# ----------------------------------------------------------------------
def batch_mode() -> None:
    print("\n--- Batch questions ---")
    print("Enter one question per line. Submit an empty line to run.")
    questions = []
    while True:
        q = input(f"Q{len(questions) + 1}: ").strip()
        if not q:
            break
        questions.append(q)

    if not questions:
        questions = [
            "What is the capital of France?",
            "What is 2 + 2?",
            "What is the highest mountain in the world?",
            "Who wrote Hamlet?",
            "What is the meaning of life?",
        ]
        print("No input given, using the default questions.")

    for q in questions:
        answer = ask(q, system="Answer briefly in one or two sentences.")
        print(f"\nQuestion: {q}\nAnswer: {answer}")


# ----------------------------------------------------------------------
# 3. Summarize a file
# ----------------------------------------------------------------------
def summarize_mode() -> None:
    print("\n--- Summarize a text file ---")
    text = read_text_file(input("Path to a .txt/.md file: "))
    if text is None:
        return

    # Keep within the model's context window for long files.
    max_chars = 12000
    if len(text) > max_chars:
        print(f"(File is long, using the first {max_chars} characters.)")
        text = text[:max_chars]

    print("\nSummary:\n")
    prompt = f"Summarize the following text in 5 bullet points:\n\n{text}"
    for chunk in client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    ):
        print(chunk["message"]["content"], end="", flush=True)
    print()


# ----------------------------------------------------------------------
# 4. Structured JSON output
# ----------------------------------------------------------------------
class TextAnalysis(BaseModel):
    summary: str
    sentiment: Literal["positive", "neutral", "negative"]
    topics: list[str]
    people_mentioned: list[str]


def structured_mode() -> None:
    print("\n--- Structured analysis --- (paste text, then an empty line)")
    lines = []
    while True:
        line = input()
        if not line:
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        print("No text provided.")
        return

    response = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": f"Analyze this text:\n\n{text}"}],
        format=TextAnalysis.model_json_schema(),
        options={"temperature": 0},
    )
    analysis = TextAnalysis.model_validate_json(response["message"]["content"])

    print("\nResult:")
    print(analysis.model_dump_json(indent=2))


# ----------------------------------------------------------------------
# 5. Image description
# ----------------------------------------------------------------------
def image_mode() -> None:
    print("\n--- Image understanding ---")
    path = Path(input("Path to an image (jpg/png): ").strip().strip('"'))
    if not path.is_file():
        print(f"File not found: {path}")
        return

    question = input("Question (Enter for 'Describe this image'): ").strip()
    question = question or "Describe this image in detail."

    print("\nAnswer:\n")
    for chunk in client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": question, "images": [str(path)]}],
        stream=True,
    ):
        print(chunk["message"]["content"], end="", flush=True)
    print()


# ----------------------------------------------------------------------
# 6. RAG: ask questions about your own documents
# ----------------------------------------------------------------------
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def load_chunks(folder: Path) -> list[tuple[str, str]]:
    """Split every .txt/.md file in a folder into paragraph chunks."""
    chunks = []
    for file in sorted(folder.rglob("*")):
        if file.suffix.lower() not in {".txt", ".md"}:
            continue
        text = file.read_text(encoding="utf-8", errors="ignore")
        for para in text.split("\n\n"):
            para = para.strip()
            if len(para) > 40:
                chunks.append((file.name, para))
    return chunks


def rag_mode() -> None:
    print("\n--- Ask your documents ---")
    folder = Path(input("Folder with .txt/.md files: ").strip().strip('"'))
    if not folder.is_dir():
        print(f"Folder not found: {folder}")
        return

    chunks = load_chunks(folder)
    if not chunks:
        print("No usable text found in that folder.")
        return

    print(f"Embedding {len(chunks)} chunks...")
    try:
        result = client.embed(model=EMBED_MODEL, input=[c[1] for c in chunks])
    except ResponseError as e:
        print(f"Embedding failed: {e}")
        print(f"Run: ollama pull {EMBED_MODEL}")
        return
    vectors = result["embeddings"]

    print("Ready. Ask questions about your files ('back' to return).")
    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() in {"back", "exit", "quit"}:
            return
        if not query:
            continue

        q_vec = client.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
        ranked = sorted(
            range(len(chunks)), key=lambda i: cosine(q_vec, vectors[i]), reverse=True
        )[:3]

        context = "\n\n".join(f"[{chunks[i][0]}]\n{chunks[i][1]}" for i in ranked)
        prompt = (
            "Answer the question using only the context below. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}"
        )

        print("Answer: ", end="", flush=True)
        for chunk in client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        ):
            print(chunk["message"]["content"], end="", flush=True)
        print("\n\nSources:", ", ".join(sorted({chunks[i][0] for i in ranked})))

def translate_mode() -> None:
    print("\n--- Translator --- (type 'back' to return)")
    language = input("Translate into which language? ").strip()

    while True:
        text = input("\nText: ").strip()
        if text.lower() == "back":
            return
        if not text:
            continue

        prompt = f"Translate the following text into {language}:\n\n{text}"

        answer = ask(
            prompt,
            system=(
                "You are a professional translator. "
                "Output only the translation, with no explanations or notes."
            ),
            temperature=0.2,
        )

        print(f"Translation: {answer}")



# ----------------------------------------------------------------------
# Main menu
# ----------------------------------------------------------------------
MENU = """
==============================
  Ollama Toolkit  ({model})
==============================
  1. Chatbot
  2. Batch questions
  3. Summarize a file
  4. Structured analysis (JSON)
  5. Describe an image
  6. Ask your documents (RAG)
  7. Translate text
  0. Quit
"""

ACTIONS = {
    "1": chat_mode,
    "2": batch_mode,
    "3": summarize_mode,
    "4": structured_mode,
    "5": image_mode,
    "6": rag_mode,
    "7": translate_mode
}


def main() -> None:
    if not check_setup():
        return

    while True:
        print(MENU.format(model=MODEL))
        choice = input("Choose an option: ").strip()
        if choice == "0":
            print("Goodbye!")
            return

        action = ACTIONS.get(choice)
        if action is None:
            print("Invalid choice.")
            continue

        try:
            action()
        except ResponseError as e:
            print(f"\nOllama error: {e}")
        except KeyboardInterrupt:
            print("\n(interrupted)")


if __name__ == "__main__":
    main()