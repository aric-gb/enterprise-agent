from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Employee
from app.db.session import get_db
from app.schemas.auth import (
    DevTokenRequest,
    PrincipalResponse,
    TokenResponse,
)
from app.security import (
    Principal,
    get_current_principal,
    issue_dev_token,
)

router = APIRouter(
    prefix="/api/auth",
    tags=["auth"],
)


@router.post("/dev-token", response_model=TokenResponse)
def create_dev_token(
    payload: DevTokenRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    settings = get_settings()
    if not settings.auth_enabled or not settings.auth_dev_token_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="开发 token 接口未启用",
        )

    employee = db.get(Employee, payload.employee_id)
    if employee is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="员工不存在",
        )

    token, expires_in = issue_dev_token(employee)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
    )


@router.get("/me", response_model=PrincipalResponse)
def get_me(
    principal: Principal | None = Depends(get_current_principal),
) -> PrincipalResponse:
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="身份认证未启用",
        )
    return PrincipalResponse(
        employee_id=principal.employee_id,
        email=principal.email,
        name=principal.name,
        department_id=principal.department_id,
        role=principal.role,
        auth_method=principal.auth_method,
    )
