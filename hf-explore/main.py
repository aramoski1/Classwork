"""In-class Activity 12 - run a Hugging Face model locally with pipeline().

Model: facebook/bart-large-mnli (zero-shot classification, MIT license).
Use case: tag news headlines by topic for Primer ("Duolingo for news").
"""

import time

from transformers import pipeline

LABELS = ["economy", "politics", "sports", "technology"]

HEADLINES = [
    "The Federal Reserve held interest rates steady and signaled two cuts next year.",
    "Nvidia unveiled a new AI chip that it says is twice as fast as its predecessor.",
    "The Celtics beat the Knicks 112-104 behind 38 points from Jayson Tatum.",
]


def main():
    start = time.perf_counter()
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    print(f"Model loaded in {time.perf_counter() - start:.1f}s\n")

    for headline in HEADLINES:
        start = time.perf_counter()
        result = classifier(headline, candidate_labels=LABELS)
        elapsed = time.perf_counter() - start
        top_label, top_score = result["labels"][0], result["scores"][0]
        print(headline)
        print(f"  -> {top_label} ({top_score:.0%})  [{elapsed:.2f}s]")
        for label, score in zip(result["labels"], result["scores"]):
            print(f"     {label:<11} {score:.2f}")
        print()


if __name__ == "__main__":
    main()
