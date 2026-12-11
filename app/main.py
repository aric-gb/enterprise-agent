from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from pydantic import BaseModel

from app.api.routes import auth, chat, employees, observability, tasks, tickets
from app.observability import configure_tracing, install_log_redaction


class HealthResponse(BaseModel):
    status: str


configure_tracing()
install_log_redaction()

app = FastAPI(
    title="Enterprise Service Desk Agent",
    version="0.1.0",
)

FastAPIInstrumentor.instrument_app(
    app,
    excluded_urls="/health,/docs,/openapi.json,/redoc",
)

app.include_router(auth.router)
app.include_router(employees.router)
app.include_router(tickets.router)
app.include_router(chat.router)
app.include_router(tasks.router)
app.include_router(observability.router)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return the backend service health status."""
    return HealthResponse(status="ok")
