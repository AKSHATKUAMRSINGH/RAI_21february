from pydantic import BaseModel
from typing import List
from pydantic import BaseModel
from typing import List

from pydantic import BaseModel
from typing import List

class HallucinationReport(BaseModel):
    entity_status: str
    entity_hallucinations: List[str]
    intent_status: str
    semantic_status: str

class EntityResult(BaseModel):
    hallucinated_entities: List[str]
    entity_status: str

class IntentResult(BaseModel):
    similarity_score: float
    intent_status: str

class SemanticResult(BaseModel):
    contradiction_label: str
    semantic_status: str

class FinalResult(BaseModel):
    entity: EntityResult
    intent: IntentResult
    semantic: SemanticResult