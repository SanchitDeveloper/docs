from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime

class InputType(str, Enum):
    TEXT = "text"
    FILE = "file"
    URL = "url"

class RegenerationMode(str, Enum):
    CREATIVE = "creative"
    CONCISE = "concise"
    TECHNICAL = "technical"

class ExportFormat(str, Enum):
    JSON = "json"
    HTML = "html"
    DOCX = "docx"
    PDF = "pdf"

class CoverLetterSection(BaseModel):
    title: str
    content: str
    order: int

class GenerationRequest(BaseModel):
    input_text: Optional[str] = None
    input_type: InputType = InputType.TEXT
    url: Optional[str] = None
    context_data: Optional[Dict[str, Any]] = None

class RegenerationRequest(BaseModel):
    proposal_id: str
    mode: RegenerationMode = RegenerationMode.CREATIVE
    feedback: Optional[str] = None

class CoverLetterResponse(BaseModel):
    id: str
    sections: List[CoverLetterSection]
    tone_detected: str
    ai_keywords_detected: bool
    humanized_mode: bool
    structured_output: Dict[str, Any]
    ui_output: str
    created_at: datetime

class ExportRequest(BaseModel):
    proposal_id: str
    format: ExportFormat

class AnalysisResult(BaseModel):
    tone: str
    complexity: str
    key_requirements: List[str]
    unclear_points: List[str]
    ai_keywords_found: bool
    suggested_sections: List[str]
