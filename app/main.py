from fastapi import FastAPI
from pydantic import BaseModel

from app.api.routes import chat, employees, tickets


class HealthResponse(BaseModel):
    status: str


app = FastAPI(
    title="Enterprise Service Desk Agent",
    version="0.1.0",
)


app.include_router(employees.router)
app.include_router(tickets.router)
app.include_router(chat.router)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return the backend service health status."""
    return HealthResponse(status="ok")
