from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import TicketPriority, TicketStatus


class TicketCreateInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    employee_name: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=5000)
    priority: TicketPriority


class TicketCreateApiInput(TicketCreateInput):
    actor_employee_id: int | None = Field(default=None, ge=1)


class TicketLookupInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    ticket_no: str = Field(min_length=3, max_length=50)


class TicketInfo(BaseModel):
    ticket_no: str
    employee_id: int
    employee_name: str
    department: str
    title: str
    description: str
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime
