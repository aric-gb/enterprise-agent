from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from jwt import PyJWKClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.models import Employee
from app.db.session import get_db


class JWTConfigurationError(RuntimeError):
    """JWT 配置不足以安全验证 token。"""


class AuthenticationError(RuntimeError):
    """Token 缺失、无效、过期或无法映射到员工。"""


@dataclass(frozen=True)
class Principal:
    employee_id: int
    email: str
    name: str
    department_id: int
    role: str
    auth_method: str


class JWTService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.jwks_url = settings.auth_jwks_url.strip()
        self.secret = settings.auth_jwt_secret.get_secret_value()
        self._jwk_client: PyJWKClient | None = None

        if not settings.auth_enabled:
            return

        if self.jwks_url:
            self._jwk_client = PyJWKClient(
                self.jwks_url,
                cache_keys=True,
                lifespan=300,
            )
        elif len(self.secret) < 32:
            raise JWTConfigurationError(
                "AUTH_JWT_SECRET 至少需要 32 个字符，或配置 AUTH_JWKS_URL"
            )

    def issue_dev_token(
        self,
        employee: Employee,
        *,
        now: datetime | None = None,
    ) -> tuple[str, int]:
        if not self.settings.auth_dev_token_enabled:
            raise AuthenticationError("开发 token 接口未启用")
        if self.jwks_url or len(self.secret) < 32:
            raise JWTConfigurationError(
                "开发 token 需要配置至少 32 字符的 AUTH_JWT_SECRET"
            )

        issued_at = now or datetime.now(UTC)
        expires_in = self.settings.auth_dev_token_ttl_seconds
        claims = {
            "sub": employee.email,
            "employee_id": employee.id,
            "email": employee.email,
            "iat": issued_at,
            "exp": issued_at + timedelta(seconds=expires_in),
            "iss": self.settings.auth_jwt_issuer,
            "aud": self.settings.auth_jwt_audience,
        }
        token = jwt.encode(claims, self.secret, algorithm="HS256")
        return token, expires_in

    def verify_token(self, token: str, db: Session) -> Principal:
        if not self.settings.auth_enabled:
            raise AuthenticationError("身份认证未启用")

        claims = self._decode(token)
        employee = self._employee_from_claims(claims, db)

        return Principal(
            employee_id=employee.id,
            email=employee.email,
            name=employee.name,
            department_id=employee.department_id,
            role=employee.role.value,
            auth_method="oidc_jwks" if self.jwks_url else "local_jwt",
        )

    def _decode(self, token: str) -> dict[str, Any]:
        common = {
            "audience": self.settings.auth_jwt_audience,
            "issuer": self.settings.auth_jwt_issuer,
            "leeway": self.settings.auth_leeway_seconds,
            "options": {
                "require": ["sub", "iat", "exp", "iss", "aud"],
            },
        }

        try:
            if self._jwk_client is not None:
                signing_key = self._jwk_client.get_signing_key_from_jwt(
                    token
                )
                return jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256"],
                    **common,
                )

            if len(self.secret) < 32:
                raise JWTConfigurationError(
                    "AUTH_JWT_SECRET 至少需要 32 个字符"
                )
            return jwt.decode(
                token,
                self.secret,
                algorithms=["HS256"],
                **common,
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError("JWT 无效或已过期") from exc

    def _employee_from_claims(
        self,
        claims: dict[str, Any],
        db: Session,
    ) -> Employee:
        employee_id_value = claims.get(
            self.settings.auth_employee_id_claim
        )
        email_value = claims.get(self.settings.auth_email_claim)
        subject = str(claims.get("sub", "")).strip()
        email = str(email_value or subject).strip().lower()

        employee: Employee | None = None
        if employee_id_value not in {None, ""}:
            try:
                employee_id = int(employee_id_value)
            except (TypeError, ValueError) as exc:
                raise AuthenticationError(
                    "JWT 中的员工编号声明无效"
                ) from exc
            employee = db.get(Employee, employee_id)
        elif email:
            employee = db.scalar(
                select(Employee).where(Employee.email == email)
            )

        if employee is None:
            raise AuthenticationError("JWT 无法映射到有效员工")

        if email and employee.email.lower() != email:
            raise AuthenticationError("JWT 员工编号与邮箱不一致")

        return employee


@lru_cache
def get_jwt_service() -> JWTService:
    return JWTService(get_settings())


def _bearer_token(request: Request) -> str:
    authorization = request.headers.get("Authorization", "").strip()
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthenticationError("缺少 Bearer JWT")
    return token.strip()


def get_current_principal(
    request: Request,
    db: Session = Depends(get_db),
) -> Principal | None:
    settings = get_settings()
    if not settings.auth_enabled:
        return None

    try:
        token = _bearer_token(request)
        return get_jwt_service().verify_token(token, db)
    except (AuthenticationError, JWTConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def resolve_actor_employee_id(
    provided_employee_id: int | None,
    principal: Principal | None,
) -> int | None:
    """认证开启时始终使用服务端 token 身份，忽略客户端员工 ID。"""

    if principal is not None:
        return principal.employee_id
    return provided_employee_id


def issue_dev_token(employee: Employee) -> tuple[str, int]:
    return get_jwt_service().issue_dev_token(employee)
