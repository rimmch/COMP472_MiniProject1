# Intelligent Student Support Assistant

COMP 472 Artificial Intelligence – Summer 2026 – Mini Project 1.

An AI-powered student support assistant that combines NLP, sentence embeddings,
semantic search, sentiment analysis, and a simple generative-style conversation
loop.

## Features

1. **Knowledge base loading** – reads `knowledge_base.csv` with pandas.
2. **Embedding generation** – `sentence-transformers` (`all-MiniLM-L6-v2`)
   encodes every stored question into a 384-dimensional vector.
3. **Semantic search** – the user query is embedded the same way, then matched
   against the knowledge base with cosine similarity (`scikit-learn`).
4. **Sentiment analysis** – Hugging Face `transformers` pipeline
   (`distilbert-base-uncased-finetuned-sst-2-english`) outputs a label and
   confidence score.
5. **Escalation logic** – if sentiment is `NEGATIVE` with confidence > 0.9,
   the assistant recommends contacting a human advisor.
6. **Conversation loop** – keeps prompting until the user types `quit`.

## Project layout

```
student_support_ai/
├── main.py              # interactive chat loop entry point
├── assistant.py         # SupportAssistant OOP module
├── knowledge_base.csv   # question/answer dataset
├── requirements.txt     # Python dependencies
├── reflection.md        # team reflection template
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```

First run downloads two models from Hugging Face (~120 MB total) and caches
them under `~/.cache/huggingface/`.

## Run

```bash
python main.py
```

Example session:

```
Welcome to Student Support AI
Type 'quit' to exit.

You: I cannot access my account and this is terrible
Sentiment: NEGATIVE (0.99)
Recommended escalation: Contact human advisor.
Answer: Visit the IT portal at it.concordia.ca and select Forgot Password...

You: Where is the registrar office?
Sentiment: NEUTRAL (0.98)
Answer: The registrar office is located in Building A room 210...

You: quit
Goodbye!
```

> The DistilBERT SST-2 model only emits `POSITIVE` and `NEGATIVE` labels.
> Strongly neutral utterances therefore tend to be classified as `POSITIVE`
> with a moderate score; the escalation rule still only fires on confident
> negatives, matching the project specification.

## How the pieces fit together

`main.py` constructs a `SupportAssistant` (which loads the CSV and both
models, then pre-computes all question embeddings) and drives an input loop.
Each turn calls `assistant.respond(text)`, which:

1. Runs sentiment analysis on the message.
2. Embeds the message and finds the closest stored question via cosine
   similarity.
3. Decides whether escalation is warranted.
4. Records the turn in conversation history.
5. Returns a `Response` dataclass that `main.py` prints.
