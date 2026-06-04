"""
Interactive entry point for the Intelligent Student Support Assistant.

Run:
    python main.py
Type 'quit' to exit.
"""

from __future__ import annotations

import os
import sys

from assistant import SupportAssistant

KNOWLEDGE_BASE_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.csv")


def print_banner() -> None:
    print("Welcome to Student Support AI")
    print("Type 'quit' to exit.\n")


def build_assistant() -> SupportAssistant:
    print("Loading knowledge base and AI models, please wait...")
    assistant = SupportAssistant(csv_path=KNOWLEDGE_BASE_PATH)
    print(f"Loaded {len(assistant.questions)} knowledge base entries.\n")
    return assistant


def chat_loop(assistant: SupportAssistant) -> None:
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Goodbye!")
            return

        try:
            response = assistant.respond(user_input)
        except Exception as exc:  # pragma: no cover - defensive guard
            print(f"[error] Could not process your message: {exc}\n")
            continue

        print(f"Sentiment: {response.sentiment_label} ({response.sentiment_score:.2f})")
        if response.escalate:
            print("Recommended escalation: Contact human advisor.")
        print(f"Answer: {response.answer}\n")


def main() -> int:
    print_banner()
    try:
        assistant = build_assistant()
    except FileNotFoundError as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[fatal] Failed to initialise assistant: {exc}", file=sys.stderr)
        return 1

    chat_loop(assistant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
