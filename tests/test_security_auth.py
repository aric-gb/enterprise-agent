from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from app.config import Settings
from app.api.dependencies import get_chat_llm_client
from app.db.models import Employee
from app.db.session import SessionLocal
from app.main import app
from app.security.auth import (
    AuthenticationError,
    JWTService,
    get_jwt_service,
    resolve_actor_employee_id,
)


def auth_settings() -> Settings:
    return Settings(
        database_url=(
            "postgresql+psycopg://agent_user:change_this_password"
            "@127.0.0.1:5433/enterprise_agent"
        ),
        auth_enabled=True,
        auth_dev_token_enabled=True,
        auth_jwt_secret=SecretStr("x" * 32),
        auth_jwt_issuer="test-issuer",
        auth_jwt_audience="test-audience",
    )


def employee_by_name(name: str) -> Employee:
    with SessionLocal() as db:
        employee = db.scalar(
            select(Employee).where(Employee.name == name)
        )
    assert employee is not None
    return employee


def test_jwt_maps_signed_employee_claim_to_database_identity() -> None:
    employee = employee_by_name("张三")
    service = JWTService(auth_settings())
    token, expires_in = service.issue_dev_token(employee)

    with SessionLocal() as db:
        principal = service.verify_token(token, db)

    assert expires_in == 3_600
    assert principal.employee_id == employee.id
    assert principal.email == employee.email
    assert principal.role == "employee"
    assert principal.auth_method == "local_jwt"


def test_tampered_or_expired_jwt_is_rejected() -> None:
    employee = employee_by_name("张三")
    service = JWTService(auth_settings())
    token, _ = service.issue_dev_token(employee)

    with SessionLocal() as db:
        parts = token.split(".")
        payload = parts[1]
        tampered_payload = payload[:10] + (
            "A" if payload[10] != "A" else "B"
        ) + payload[11:]
        tampered = ".".join([parts[0], tampered_payload, parts[2]])
        with pytest.raises(AuthenticationError):
            service.verify_token(tampered, db)

        expired, _ = service.issue_dev_token(
            employee,
            now=datetime.now(UTC) - timedelta(hours=3),
        )
        with pytest.raises(AuthenticationError):
            service.verify_token(expired, db)


def test_authenticated_actor_overrides_client_supplied_employee_id() -> None:
    employee = employee_by_name("张三")
    service = JWTService(auth_settings())
    token, _ = service.issue_dev_token(employee)

    with SessionLocal() as db:
        principal = service.verify_token(token, db)

    assert resolve_actor_employee_id(999_999, principal) == employee.id


def test_enabled_auth_rejects_request_without_bearer_token(
    monkeypatch,
) -> None:
    settings = auth_settings()
    monkeypatch.setattr(
        "app.security.auth.get_settings",
        lambda: settings,
    )
    get_jwt_service.cache_clear()
    client = TestClient(app)
    llm_dependency_called = False

    def unavailable_llm():
        nonlocal llm_dependency_called
        llm_dependency_called = True
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM unavailable",
        )

    app.dependency_overrides[get_chat_llm_client] = unavailable_llm

    try:
        response = client.post(
            "/api/chat",
            json={"message": "你好"},
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert llm_dependency_called is False
    finally:
        app.dependency_overrides.clear()
        get_jwt_service.cache_clear()


def test_dev_token_endpoint_returns_identity_from_token(
    monkeypatch,
) -> None:
    employee = employee_by_name("张三")
    settings = auth_settings()
    monkeypatch.setattr(
        "app.security.auth.get_settings",
        lambda: settings,
    )
    monkeypatch.setattr(
        "app.api.routes.auth.get_settings",
        lambda: settings,
    )
    get_jwt_service.cache_clear()
    client = TestClient(app)

    try:
        token_response = client.post(
            "/api/auth/dev-token",
            json={"employee_id": employee.id},
        )
        assert token_response.status_code == 200
        token = token_response.json()["access_token"]

        me_response = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_response.status_code == 200
        body = me_response.json()
        assert body["employee_id"] == employee.id
        assert body["email"] == employee.email
        assert body["auth_method"] == "local_jwt"
    finally:
        get_jwt_service.cache_clear()
