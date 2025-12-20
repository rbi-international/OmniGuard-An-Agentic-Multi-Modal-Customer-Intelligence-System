from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime
from enum import Enum

class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical_support"
    GENERAL = "general_inquiry"

class CustomerTicket(BaseModel):
    """
    Strict Data Contract for Incoming Support Tickets.
    """
    ticket_id: str = Field(..., description="Unique UUID for the ticket")
    customer_id: str = Field(..., description="Anonymized Customer ID")
    timestamp: datetime = Field(default_factory=datetime.now)
    
    # Multi-Modal Inputs
    text_content: str = Field(..., min_length=5, description="The raw text or transcript")
    audio_path: Optional[str] = Field(None, description="Path to S3/Local audio file")
    
    # Metadata
    platform: str = Field("web", pattern="^(web|mobile|call_center)$")
    priority_score: float = Field(0.0, ge=0.0, le=1.0)

    @field_validator('text_content')
    @classmethod
    def clean_text(cls, v: str) -> str:
        """Sanitize text input immediately upon validation."""
        return " ".join(v.split())

    class Config:
        json_schema_extra = {
            "example": {
                "ticket_id": "123e4567-e89b-12d3-a456-426614174000",
                "customer_id": "CUST_999",
                "text_content": "I was charged twice for my subscription.",
                "platform": "web",
                "priority_score": 0.8
            }
        }