from pydantic import BaseModel, ConfigDict, Field

from app.db.models import EmployeeRole


class EmployeeLookupInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    employee_name: str = Field(min_length=1, max_length=100)


class EmployeeInfo(BaseModel):
    employee_id: int
    name: str
    email: str
    department: str
    role: EmployeeRole
