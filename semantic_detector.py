from transformers import pipeline

nli_model = pipeline(
    "text-classification",
    model="roberta-large-mnli"
)

def detect_semantic_hallucination(paragraph: str, answer: str):

    result = nli_model(f"{paragraph} </s></s> {answer}")

    label = result[0]["label"]

    if label == "CONTRADICTION":
        return "Contradiction Detected – Answer conflicts with paragraph."
    elif label == "NEUTRAL":
        return "Unsupported Information – Answer adds content not in paragraph."
    else:
        return "Semantically Grounded – Answer supported by paragraph."