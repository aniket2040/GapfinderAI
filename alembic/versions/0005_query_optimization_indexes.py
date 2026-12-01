"""query optimization indexes

Every foreign key already has a B-tree index (0001, 0003) and so do the
single columns the API filters on. This migration adds composite and
expression indexes for the queries that filter on one column and then sort
or page on another:

- ``users``: ``lower(email)`` (login and enrollment look users up with
  ``lower(email) = ...``, which the unique index on ``email`` cannot serve).
- ``documents`` (user, uploaded_at, id), ``revision_plans`` (user,
  created_at, id), ``assistant_sessions`` (user, started_at, id),
  ``gap_reports`` (user, generated_at, id) and ``assistant_messages``
  (session, timestamp, id): paginated "newest first" lists and "latest
  report" lookups. PostgreSQL scans these backwards for ``ORDER BY ... DESC``.
- ``quiz_attempts`` (user, quiz, status) and (user, completed_at);
  ``study_activities`` (user, completed_at): attempt lookups and time-range
  performance queries of one user.
- ``questions`` (user, topic); ``topic_content_mappings`` (topic,
  confidence_score): ownership checks and best-matching chunks of a topic.
- ``audit_logs`` (user, created_at) and (event_type, created_at).
- ``classes`` (teacher, lower(name)): class list order and the
  case-insensitive name check.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-03 09:00:00.000000+00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0005'
down_revision: Union[str, None] = '0004'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# (index name, table, columns); a ``sa.text`` column is an expression.
INDEXES: tuple[tuple[str, str, tuple], ...] = (
    ('ix_users_email_lower', 'users', (sa.text('lower(email)'),)),
    ('ix_documents_user_id_uploaded_at', 'documents', ('user_id', 'uploaded_at', 'id')),
    ('ix_questions_user_id_topic_id', 'questions', ('user_id', 'topic_id')),
    ('ix_quiz_attempts_user_id_quiz_id_status', 'quiz_attempts', ('user_id', 'quiz_id', 'status')),
    ('ix_quiz_attempts_user_id_completed_at', 'quiz_attempts', ('user_id', 'completed_at')),
    ('ix_gap_reports_user_id_generated_at', 'gap_reports', ('user_id', 'generated_at', 'id')),
    ('ix_revision_plans_user_id_created_at', 'revision_plans', ('user_id', 'created_at', 'id')),
    ('ix_study_activities_user_id_completed_at', 'study_activities', ('user_id', 'completed_at')),
    ('ix_assistant_sessions_user_id_started_at', 'assistant_sessions', ('user_id', 'started_at', 'id')),
    ('ix_assistant_messages_session_id_timestamp', 'assistant_messages', ('session_id', 'timestamp', 'id')),
    ('ix_topic_content_mappings_topic_id_confidence_score', 'topic_content_mappings', ('topic_id', 'confidence_score')),
    ('ix_audit_logs_user_id_created_at', 'audit_logs', ('user_id', 'created_at')),
    ('ix_audit_logs_event_type_created_at', 'audit_logs', ('event_type', 'created_at')),
    ('ix_classes_teacher_id_lower_name', 'classes', ('teacher_id', sa.text('lower(name)'))),
)


def upgrade() -> None:
    for name, table, columns in INDEXES:
        op.create_index(name, table, list(columns), unique=False)


def downgrade() -> None:
    for name, table, _columns in reversed(INDEXES):
        op.drop_index(name, table_name=table)
