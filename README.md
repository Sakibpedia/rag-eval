# rag-eval

Evaluation metrics for retrieval systems, implemented from scratch.

```python
from rag_eval import evaluate

queries = [
    {"retrieved": ["a", "b", "c"], "relevant": ["a", "c"]},
    {"retrieved": ["x", "a"], "relevant": ["a"]},
]
evaluate(queries, k=2)
# {'queries': 2, 'k': 2, 'precision@k': 0.5, 'recall@k': 0.75, 'mrr': 0.75}
```

`precision_at_k`, `recall_at_k` and `reciprocal_rank` are also available individually. Empty inputs return `0.0` rather than raising.

`python -m unittest discover -s tests` — 4 tests. MIT licensed.
