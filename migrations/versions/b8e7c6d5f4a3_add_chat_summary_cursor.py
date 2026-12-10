"""add rolling summary cursor

Revision ID: b8e7c6d5f4a3
Revises: a7f2c1d9e6b4
Create Date: 2026-12-09 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b8e7c6d5f4a3"
down_revision: str | Sequence[str] | None = "a7f2c1d9e6b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Track how much of a session is covered by the rolling summary."""

    op.add_column(
        "chat_sessions",
        sa.Column(
            "summary_until_message_id",
            sa.Integer(),
            nullable=True,
        ),
    )


def downgrade() -> None:
    """Remove the rolling summary cursor."""

    op.drop_column("chat_sessions", "summary_until_message_id")
