from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

model = SentenceTransformer("all-MiniLM-L6-v2")
nlp = spacy.load("en_core_web_sm")

def detect_intent_shift(paragraph: str, answer: str):

    emb1 = model.encode([paragraph])
    emb2 = model.encode([answer])

    score = cosine_similarity(emb1, emb2)[0][0]

    if score < 0.65:

        # Extract key nouns from paragraph and answer
        para_doc = nlp(paragraph)
        ans_doc = nlp(answer)

        para_keywords = {token.text for token in para_doc if token.pos_ in ["PROPN", "NOUN"]}
        ans_keywords = {token.text for token in ans_doc if token.pos_ in ["PROPN", "NOUN"]}

        # What answer focuses on that paragraph doesn't
        drifted_terms = ans_keywords - para_keywords

        if drifted_terms:
            drift_info = ", ".join(drifted_terms)
            return f"Intent Drift Detected – Answer shifts focus to {drift_info}."
        else:
            return "Intent Drift Detected – Answer meaning differs from paragraph."

    else:
        return "Intent Consistent"