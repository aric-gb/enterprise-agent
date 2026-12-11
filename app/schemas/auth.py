from pydantic import BaseModel, Field


class DevTokenRequest(BaseModel):
    employee_id: int = Field(ge=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class PrincipalResponse(BaseModel):
    employee_id: int
    email: str
    name: str
    department_id: int
    role: str
    auth_method: str
