# Mini Project 1 – Reflection

**Course:** COMP 472 Artificial Intelligence – Summer 2026
**Project:** Intelligent Support Assistant with Sentiment Analysis and Retrieval

## 1. Team members

| Name | Student ID |
|------|-----------|
| _Fill in_ | _Fill in_ |
| _Fill in_ | _Fill in_ |
| _Fill in_ | _Fill in_ |

## 2. Individual contributions

| Member | Components owned |
|--------|------------------|
| _Name 1_ | e.g. knowledge base design, CSV loading, error handling |
| _Name 2_ | e.g. embedding generation, semantic search, cosine similarity |
| _Name 3_ | e.g. sentiment pipeline, escalation logic, conversation loop, testing |

> Each member contributed to code review and to writing this reflection.
> All members reviewed every module so anyone can answer questions during the demo.

## 3. Difficulties and how we overcame them

- **Choosing an embedding model.** We initially tried larger models but
  load time was slow. We switched to `all-MiniLM-L6-v2` which gives strong
  semantic results with a small footprint.
- **Understanding cosine similarity.** We read the scikit-learn docs and
  used `cosine_similarity` from `sklearn.metrics.pairwise`, which already
  handles the dot-product-over-norms computation for us.
- **Sentiment model only outputs POSITIVE/NEGATIVE.** The default
  DistilBERT SST-2 model has two labels. We kept the escalation rule
  (negative + confidence > 0.9) as specified and noted this behaviour in
  the README.
- **First-run download time.** The Hugging Face cache had to download the
  models on the first run; subsequent runs are fast.

## 4. Time spent per component

| Component | Estimated | Actual |
|-----------|-----------|--------|
| Understanding embeddings | 1 h | _fill in_ |
| Environment setup (Python, pip, venv) | 1 h | _fill in_ |
| Getting familiar with Python | 1 h | _fill in_ |
| Semantic search implementation | 2 h | _fill in_ |
| Sentiment analysis implementation | 2 h | _fill in_ |
| Conversation loop | 1 h | _fill in_ |
| Testing and debugging | 2 h | _fill in_ |
| **Total** | **10 h** | _fill in_ |
