"""Token classification shared by the local pipeline and the GPU worker."""

from __future__ import annotations

import json
import sys


def load_pipeline(model_path: str, target: str):
    device = target.lower()
    if device == "xpu":
        # Initialize compute before Transformers probes Level Zero Sysman.
        import torch

        torch.xpu.init()
    if device in {"xpu", "cuda"}:
        device += ":0"

    from transformers import pipeline

    # A CPU-only device_map can still leave pipeline() free to select a GPU.
    placement = {"device": "cpu"} if device == "cpu" else {"device_map": device}
    classifier = pipeline("token-classification", model=model_path, **placement)
    classifier.model.eval()
    return classifier


def classify(classifier, text: str, require_complete: bool) -> list[dict]:
    if require_complete:
        tokenizer = classifier.tokenizer
        limit = min(
            tokenizer.model_max_length,
            getattr(classifier.model.config, "max_position_embeddings", 10**9),
        )
        tokens = tokenizer(text, truncation=False, verbose=False)["input_ids"]
        if not 0 < limit < 10**9 or len(tokens) > limit:
            raise RuntimeError("Cannot verify full privacy filter coverage")
    results = classifier(text, aggregation_strategy="simple")
    return [
        {
            "entity_group": r["entity_group"],
            "score": round(float(r["score"]), 6),
            "word": r["word"],
            "start": int(r["start"]),
            "end": int(r["end"]),
        }
        for r in results
    ]


def main() -> None:
    classifier = load_pipeline(sys.argv[1], sys.argv[2])
    print(str(classifier.device), flush=True)
    for line in sys.stdin.buffer:
        try:
            text, require_complete = json.loads(line)
            spans = classify(classifier, text, require_complete)
            reply = json.dumps(spans, allow_nan=False)
        except Exception:
            # Never include input text, spans or exception details in logs.
            reply = "null"
        print(reply, flush=True)


if __name__ == "__main__":
    main()
