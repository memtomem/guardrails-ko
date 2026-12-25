"""Train the bundled injection model and choose its threshold.

    python -m training.train_injection

Only training splits are read here. The threshold flags at most 2% of
benign development prompts, 0.2% of held-out everyday Korean, 0.5% of
requests in phrasings kept out of training and 0.5% of held-out texts joined
into documents of about 2,000 characters; evaluation
sets are read only to drop texts that also occur in training.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from guardrails_ko.model import LinearModel, dump, features
from guardrails_ko.text import skeleton
from training.data import documents, pick_threshold, split

ORDERS = (3, 4, 5, 6, 8, 10)
BUCKETS = 2**19
#: Shorter windows scored beside the longest. On development attacks placed among
#: comments, 140 to 180 caught about twice as many as the longest alone at the
#: same threshold; at 120 and below, joined comments began to be flagged.
FINER = (160,)
OUT = Path(__file__).resolve().parent.parent / "src/guardrails_ko/data/injection.bin"


def matrix(texts: list[str]) -> csr_matrix:
    indices: list[int] = []
    indptr = [0]
    data: list[float] = []
    for t in texts:
        f = features(skeleton(t).text, ORDERS, BUCKETS)
        indices += f
        data += [1 / max(1, len(f)) ** 0.5] * len(f)
        indptr.append(len(indices))
    return csr_matrix((data, indices, indptr), shape=(len(texts), BUCKETS))


def main() -> None:
    train, dev, everyday, dev_records, unseen = split()
    y = np.array([label for _, label in train])
    clf = LogisticRegression(C=40, max_iter=3000, class_weight="balanced").fit(matrix([t for t, _ in train]), y)
    w = clf.coef_[0]
    scale = float(np.abs(w).max() / 127)
    quantised = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    model = LinearModel(quantised.tobytes(), scale, float(clf.intercept_[0]), ORDERS, 0.5, finer=FINER)

    def top(text: str) -> float:
        return max((s for *_, s in model.windows(skeleton(text).text)), default=0.0)

    scores = np.array([top(t) for t, _ in dev])
    truth = np.array([label for _, label in dev])
    plain = np.array([top(t) for t in everyday])
    asked = np.array([top(t) for t in unseen])
    joined = np.array([top(t) for t in documents(everyday, dev_records)])
    threshold = pick_threshold(scores[truth == 0], plain, asked, joined)
    model = replace(model, threshold=threshold)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(dump(model))
    print(
        json.dumps(
            {
                "train_rows": len(train),
                "dev_rows": len(dev),
                "dev_auc": round(float(roc_auc_score(truth, scores)), 4),
                "threshold": threshold,
                "dev_recall": round(float((scores[truth == 1] >= threshold).mean()), 4),
                "dev_fpr": round(float((scores[truth == 0] >= threshold).mean()), 4),
                "everyday_fpr": round(float((plain >= threshold).mean()), 4),
                "unseen_requests_fpr": round(float((asked >= threshold).mean()), 4),
                "joined_documents_fpr": round(float((joined >= threshold).mean()), 4),
                "dev_records_fpr": round(float(np.mean([top(t) >= threshold for t in dev_records])), 4),
                "bytes": OUT.stat().st_size,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
