from pydantic import BaseModel, Field
from typing import List, Optional

class KeywordItem(BaseModel):
    keyword: str
    search_volume: int
    cpc: float
    kd: int
    topic: Optional[str] = None
    specialization: Optional[str] = None
    subtopic: Optional[str] = None
    search_intent: Optional[str] = None
    search_intents: List[str] = Field(default_factory=list)
    original_keyword: Optional[str] = None
    is_corrected: bool = False
    keyword_role: Optional[str] = None
    refined_intent: Optional[str] = None
    keyword_scale: Optional[str] = None

class IntentGroup(BaseModel):
    intent_name: str
    main_keyword: Optional[KeywordItem] = None
    minor_keywords: List[KeywordItem] = Field(default_factory=list)
    semantic_keywords: List[KeywordItem] = Field(default_factory=list)
    total_volume: int = 0
