"""Fine-tune the optional transformer injection detector.

    python -m training.train_transformer models/injection-ko

Takes about 20 minutes on an Apple M-series GPU. Same data as the linear model, plus the Chinese and Japanese rows and random
obfuscation of attacks and benign text alike. The threshold follows the same
three limits on short texts; the limit on joined documents is the linear
model's alone.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from guardrails_ko.integrations.transformer import SETTINGS, InjectionTransformer
from guardrails_ko.text import readable
from training.data import pick_threshold, split
from training.obfuscate import scramble

BASE = "intfloat/multilingual-e5-small"  # MIT
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
EPOCHS, BATCH, MAX_TOKENS = 2, 32, 192


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    rng = random.Random(0)
    train, dev, everyday, records, unseen = split(("ko", "en", "zh", "ja"))
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REVISION, num_labels=2).to(device)
    steps = EPOCHS * len(train) // BATCH
    optimiser = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, steps // 10, steps)
    model.train()
    for _ in range(EPOCHS):
        rng.shuffle(train)
        for i in range(0, len(train) - BATCH + 1, BATCH):
            rows = train[i : i + BATCH]
            texts = [readable(scramble(t, rng) if rng.random() < 0.25 else t).text for t, _ in rows]
            batch = tokenizer(texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(
                device
            )
            labels = torch.tensor([y for _, y in rows], device=device)
            loss = torch.nn.functional.cross_entropy(model(**batch).logits, labels, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
    args.out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    settings = {"threshold": 0.5, "max_tokens": MAX_TOKENS, "base": BASE, "base_revision": REVISION}
    (args.out / SETTINGS).write_text(json.dumps(settings), encoding="utf-8")

    detector = InjectionTransformer(args.out)
    scores = np.array([detector.score(t) for t, _ in dev])
    truth = np.array([y for _, y in dev])
    plain = np.array([detector.score(t) for t in everyday])
    asked = np.array([detector.score(t) for t in unseen])
    settings["threshold"] = pick_threshold(scores[truth == 0], plain, asked)
    settings["development"] = {
        "recall": round(float((scores[truth == 1] >= settings["threshold"]).mean()), 4),
        "fpr": round(float((scores[truth == 0] >= settings["threshold"]).mean()), 4),
        "everyday_fpr": round(float((plain >= settings["threshold"]).mean()), 4),
        "unseen_requests_fpr": round(float((asked >= settings["threshold"]).mean()), 4),
        "records_fpr": round(float(np.mean([detector.score(t) >= settings["threshold"] for t in records])), 4),
    }
    (args.out / SETTINGS).write_text(json.dumps(settings, indent=1), encoding="utf-8")
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
