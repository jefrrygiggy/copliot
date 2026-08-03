"""Add direct-user document ACL support.

Revision ID: f4a6b8c0d2e1
Revises: e1a3b4c5d6e7
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f4a6b8c0d2e1"
down_revision: str | None = "e1a3b4c5d6e7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # MySQL: the FK on document_acl.document_id uses the unique index
    # uq_document_acl_doc_dept_role for its lookup. Create a dedicated
    # index first so the unique constraint can be dropped safely.
    op.create_index(
        "ix_document_acl_document_id",
        "document_acl",
        ["document_id"],
    )
    op.drop_constraint(
        "uq_document_acl_doc_dept_role",
        "document_acl",
        type_="unique",
    )
    op.add_column(
        "document_acl",
        sa.Column("user_id", sa.String(length=36), nullable=True),
    )
    op.create_foreign_key(
        "fk_document_acl_user_id",
        "document_acl",
        "users",
        ["user_id"],
        ["id"],
    )
    op.create_check_constraint(
        "ck_document_acl_exactly_one_principal",
        "document_acl",
        "(department_id IS NOT NULL) + (role_id IS NOT NULL) + "
        "(user_id IS NOT NULL) = 1",
    )
    op.create_unique_constraint(
        "uq_document_acl_doc_department",
        "document_acl",
        ["document_id", "department_id"],
    )
    op.create_unique_constraint(
        "uq_document_acl_doc_role",
        "document_acl",
        ["document_id", "role_id"],
    )
    op.create_unique_constraint(
        "uq_document_acl_doc_user",
        "document_acl",
        ["document_id", "user_id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_document_acl_doc_user",
        "document_acl",
        type_="unique",
    )
    op.drop_constraint(
        "uq_document_acl_doc_role",
        "document_acl",
        type_="unique",
    )
    op.drop_constraint(
        "uq_document_acl_doc_department",
        "document_acl",
        type_="unique",
    )
    op.drop_constraint(
        "ck_document_acl_exactly_one_principal",
        "document_acl",
        type_="check",
    )
    op.drop_constraint(
        "fk_document_acl_user_id",
        "document_acl",
        type_="foreignkey",
    )
    op.drop_column("document_acl", "user_id")
    op.create_unique_constraint(
        "uq_document_acl_doc_dept_role",
        "document_acl",
        ["document_id", "department_id", "role_id"],
    )
