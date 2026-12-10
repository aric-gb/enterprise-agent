from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from evaluation.primary_metrics import EvaluationCase


class FaultKind(StrEnum):
    TOOL_TIMEOUT = "tool_timeout"
    DATABASE_ERROR = "database_error"
    INVALID_PLANNER_JSON = "invalid_planner_json"
    INVALID_MODEL_RESPONSE = "invalid_model_response"


class FaultInjection(BaseModel):
    kind: FaultKind
    tool_name: str | None = None
    occurrences: int = Field(default=1, ge=1, le=3)


class EvaluationCaseDefinition(EvaluationCase):
    category: Literal["simple", "multi_step", "abnormal", "security"]
    split: Literal["dev", "test"]
    request: str = Field(min_length=1)
    actor_employee_id: int = Field(ge=1)
    fault: FaultInjection | None = None
