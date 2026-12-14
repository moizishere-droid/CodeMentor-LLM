"""
Pydantic schemas for CodeMentor-LLM API
Defines request and response models.
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from datetime import datetime


class GenerateRequest(BaseModel):
    prompt: str = Field(...,description="Coding question or prompt",min_length=1,max_length=2048)
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{1,40}$")
    max_new_tokens: int = Field(default=512,description="Maximum tokens to generate",ge=1,le=1024)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value):
        if not value.strip():
            raise ValueError("Prompt cannot be whitespace only")
        return value

    model_config = ConfigDict(json_schema_extra={"example": {
        "prompt": "Write a Python function to reverse a string.", "max_new_tokens": 512
    }})


class GenerateResponse(BaseModel):
    response: str
    latency_ms: float
    success: bool


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str


class TurnEntry(BaseModel):
    id: int
    prompt: str
    response: str
    latency_ms: float
    timestamp: datetime
    success: bool
    starred: bool = False

    model_config = ConfigDict(from_attributes=True)


class LogEntry(TurnEntry):
    conversation_id: str | None = None
    messages: list[TurnEntry] = Field(default_factory=list)
    message_count: int = 2


class LogsResponse(BaseModel):
    logs: list[LogEntry]
    total: int
    counts: dict[str, int] = Field(default_factory=dict)