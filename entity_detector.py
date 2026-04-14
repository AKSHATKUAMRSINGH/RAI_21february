import spacy

nlp = spacy.load("en_core_web_sm")

def detect_entity_hallucination(paragraph: str, answer: str):

    para_doc = nlp(paragraph)
    ans_doc = nlp(answer)
    para_entities = {ent.text.lower() for ent in para_doc.ents if ent.label_ != "ORG"}
    ans_entities = {ent.text.lower() for ent in ans_doc.ents if ent.label_ != "ORG"}

    hallucinated = list(ans_entities - para_entities)

    if hallucinated:
        status = "Entity Hallucination Detected"
    else:
        status = "No Entity Hallucination"

    return hallucinated, status