"""audit log extensions

Extends ``audit_logs`` (created in 0001) for the audit trail of AI decisions,
user actions and resource access (Req 11.6):

- ``component`` (indexed), ``status`` (``success``/``failure``, default
  ``success``), ``error_type`` and ``processing_steps`` (JSONB) columns.
- Three more ``audit_log_type`` values (``topic_mapped``, ``user_action``,
  ``resource_access``). The enum is a VARCHAR with a CHECK constraint, so the
  constraint is recreated with the longer value list.

Downgrade deletes the rows that use the new event types, because they would
violate the restored constraint.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-02 09:00:00.000000+00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# op.f() keeps the metadata naming convention from adding another prefix
CONSTRAINT_NAME = op.f('ck_audit_logs_audit_log_type')

OLD_TYPES = (
    'question_generated', 'answer_evaluated', 'gap_analyzed', 'plan_generated',
    'user_login', 'document_uploaded', 'quiz_created', 'quiz_completed',
    'assistant_response',
)
NEW_TYPES = ('topic_mapped', 'user_action', 'resource_access')


def _in_list(values: Sequence[str]) -> str:
    return "event_type IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def _drop_event_type_check() -> None:
    """Drop the event_type CHECK constraint under whatever name it has.

    0001 creates it as ``audit_log_type`` (the migration metadata has no
    naming convention), while databases built from the models carry
    ``ck_audit_logs_audit_log_type``.
    """
    bind = op.get_bind()
    names = bind.execute(sa.text(
        "SELECT conname FROM pg_constraint "
        "WHERE conrelid = 'audit_logs'::regclass AND contype = 'c' "
        "AND pg_get_constraintdef(oid) LIKE '%event_type%'"
    )).scalars().all()
    for name in names:
        op.execute(sa.text(f'ALTER TABLE audit_logs DROP CONSTRAINT IF EXISTS "{name}"'))


def upgrade() -> None:
    op.add_column('audit_logs', sa.Column('component', sa.String(length=100), nullable=True))
    op.add_column('audit_logs', sa.Column('status', sa.String(length=20), server_default='success', nullable=False))
    op.add_column('audit_logs', sa.Column('error_type', sa.String(length=100), nullable=True))
    op.add_column('audit_logs', sa.Column('processing_steps', postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.create_index(op.f('ix_audit_logs_component'), 'audit_logs', ['component'], unique=False)

    _drop_event_type_check()
    op.create_check_constraint(CONSTRAINT_NAME, 'audit_logs', _in_list(OLD_TYPES + NEW_TYPES))


def downgrade() -> None:
    op.execute(sa.text(f"DELETE FROM audit_logs WHERE {_in_list(NEW_TYPES)}"))
    _drop_event_type_check()
    op.create_check_constraint(CONSTRAINT_NAME, 'audit_logs', _in_list(OLD_TYPES))

    op.drop_index(op.f('ix_audit_logs_component'), table_name='audit_logs')
    op.drop_column('audit_logs', 'processing_steps')
    op.drop_column('audit_logs', 'error_type')
    op.drop_column('audit_logs', 'status')
    op.drop_column('audit_logs', 'component')
