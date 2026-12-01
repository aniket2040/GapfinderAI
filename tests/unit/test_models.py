"""
Unit tests for the GapFinder AI database models (task 2.6, Req 10.2).

Tests cover:
- Model validation and constraints (NOT NULL, UNIQUE, CHECK, enum values,
  defaults, naming-convention constraint names)
- Relationship mappings (back_populates pairs, cascades, ON DELETE behaviour,
  self-referential topic tree, ordering)
- JSONB field serialization (PostgreSQL DDL plus round-trips of nested
  objects, lists, unicode and NULL)

These tests run without PostgreSQL. Behavioural tests use an in-memory
SQLite database built from a copy of ``Base.metadata`` in which the
PostgreSQL-only server defaults (``gen_random_uuid()``, ``'{}'::jsonb``) and
the GIN full-text index are adapted or removed. ``JSONB`` is a subclass of
the generic ``JSON`` type, so SQLite uses the same JSON serialization path
for it. Column types, CHECK, UNIQUE and FOREIGN KEY constraints are kept
unchanged, and SQLite enforces all of them (foreign keys are enabled via
``PRAGMA foreign_keys=ON``). PostgreSQL-specific DDL is checked by compiling
against the PostgreSQL dialect.
"""

import uuid
from datetime import date

import pytest
from sqlalchemy import (
    CheckConstraint,
    MetaData,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable, DefaultClause

from backend.database.base import Base
from backend.models import (
    Answer,
    AssistantMessage,
    AssistantSession,
    AuditLog,
    ClassEnrollment,
    Classroom,
    ContentChunk,
    Document,
    GapReport,
    Question,
    Quiz,
    QuizAttempt,
    RevisionPlan,
    StudyActivity,
    Topic,
    TopicContentMapping,
    User,
)
from backend.models.analytics import ActivityType, PlanStatus
from backend.models.assistant import MessageRole
from backend.models.audit import AuditLogType
from backend.models.document import DocumentType, UploadStatus
from backend.models.quiz import AttemptStatus, DifficultyLevel, QuestionType
from backend.models.topic import MappingMethod
from backend.models.user import UserRole


# ---------------------------------------------------------------------------
# SQLite test database
# ---------------------------------------------------------------------------


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    """Render JSONB as SQLite's JSON type (DDL only; binding uses JSON)."""
    return "JSON"


def _sqlite_metadata() -> MetaData:
    """Copy of ``Base.metadata`` with PostgreSQL-only DDL adapted for SQLite."""
    metadata = MetaData(naming_convention=Base.metadata.naming_convention)
    for table in Base.metadata.sorted_tables:
        copy = table.to_metadata(metadata)
        for column in copy.columns:
            default = column.server_default
            if default is None:
                continue
            sql = str(getattr(default, "arg", ""))
            if "gen_random_uuid" in sql:
                # Client-side uuid.uuid4 default still applies
                column.server_default = None
            elif "::jsonb" in sql:
                column.server_default = DefaultClause(text("'{}'"))
        for index in list(copy.indexes):
            if index.dialect_options["postgresql"].get("using") == "gin":
                copy.indexes.discard(index)
    return metadata


@pytest.fixture
def session():
    """Fresh in-memory SQLite database with all model tables."""
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    _sqlite_metadata().create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


# ---------------------------------------------------------------------------
# Object builders
# ---------------------------------------------------------------------------


def make_user(email: str = "student@example.com", **kw) -> User:
    return User(
        email=email,
        password_hash=kw.pop("password_hash", "hashed"),
        full_name=kw.pop("full_name", "Test Student"),
        **kw,
    )


def make_document(user: User, **kw) -> Document:
    return Document(
        user=user,
        file_name=kw.pop("file_name", "syllabus.pdf"),
        file_path=kw.pop("file_path", "uploads/syllabus.pdf"),
        file_size=kw.pop("file_size", 1024),
        mime_type=kw.pop("mime_type", "application/pdf"),
        document_type=kw.pop("document_type", DocumentType.SYLLABUS),
        **kw,
    )


def make_chunk(document: Document, index: int = 0, **kw) -> ContentChunk:
    return ContentChunk(
        document=document,
        chunk_index=index,
        content=kw.pop("content", f"chunk {index}"),
        content_hash=kw.pop("content_hash", "0" * 64),
        token_count=kw.pop("token_count", 10),
        **kw,
    )


def make_topic(user: User, name: str = "Calculus", **kw) -> Topic:
    return Topic(user=user, name=name, **kw)


def make_question(user: User, topic: Topic, **kw) -> Question:
    return Question(
        user=user,
        topic=topic,
        question_type=kw.pop("question_type", QuestionType.MULTIPLE_CHOICE),
        difficulty=kw.pop("difficulty", DifficultyLevel.EASY),
        question_text=kw.pop("question_text", "What is 2 + 2?"),
        correct_answer=kw.pop("correct_answer", "B"),
        explanation=kw.pop("explanation", "Basic arithmetic."),
        source_chunks=kw.pop("source_chunks", []),
        citations=kw.pop("citations", []),
        **kw,
    )


def make_quiz(user: User, **kw) -> Quiz:
    return Quiz(
        user=user,
        title=kw.pop("title", "Quiz 1"),
        configuration=kw.pop("configuration", {}),
        question_ids=kw.pop("question_ids", []),
        **kw,
    )


ALL_MODELS = [
    User,
    Document,
    ContentChunk,
    Topic,
    TopicContentMapping,
    Question,
    Quiz,
    QuizAttempt,
    Answer,
    GapReport,
    RevisionPlan,
    StudyActivity,
    AssistantSession,
    AssistantMessage,
    AuditLog,
    Classroom,
    ClassEnrollment,
]


# ---------------------------------------------------------------------------
# Validation and constraints
# ---------------------------------------------------------------------------


class TestModelDefinitions:
    """Static checks on table definitions."""

    def test_all_models_registered_with_expected_tables(self):
        expected = {
            "users", "documents", "content_chunks", "topics",
            "topic_content_mappings", "questions", "quizzes", "quiz_attempts",
            "answers", "gap_reports", "revision_plans", "study_activities",
            "assistant_sessions", "assistant_messages", "audit_logs",
            "classes", "class_enrollments",
        }
        assert {m.__tablename__ for m in ALL_MODELS} == expected
        assert expected <= set(Base.metadata.tables)

    @pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
    def test_uuid_primary_key(self, model):
        pk = model.__table__.primary_key
        assert [c.name for c in pk.columns] == ["id"]
        assert pk.name == f"pk_{model.__tablename__}"

    @pytest.mark.parametrize(
        "model,constraint_names",
        [
            (Document, {"ck_documents_file_size_non_negative"}),
            (
                ContentChunk,
                {
                    "ck_content_chunks_chunk_index_non_negative",
                    "ck_content_chunks_token_count_non_negative",
                },
            ),
            (
                Topic,
                {"ck_topics_importance_range", "ck_topics_hierarchy_level_positive"},
            ),
            (
                TopicContentMapping,
                {"ck_topic_content_mappings_confidence_score_range"},
            ),
            (
                Answer,
                {
                    "ck_answers_evaluation_score_range",
                    "ck_answers_evaluation_confidence_range",
                },
            ),
            (RevisionPlan, {"ck_revision_plans_total_time_minutes_non_negative"}),
            (StudyActivity, {"ck_study_activities_duration_minutes_non_negative"}),
        ],
        ids=lambda v: v.__name__ if isinstance(v, type) else "",
    )
    def test_check_constraints_follow_naming_convention(self, model, constraint_names):
        names = {
            c.name for c in model.__table__.constraints if isinstance(c, CheckConstraint)
        }
        assert constraint_names <= names

    @pytest.mark.parametrize(
        "model,columns",
        [
            (ContentChunk, ("document_id", "chunk_index")),
            (TopicContentMapping, ("topic_id", "chunk_id")),
            (Answer, ("attempt_id", "question_id")),
            (Classroom, ("teacher_id", "name")),
            (ClassEnrollment, ("class_id", "student_id")),
        ],
        ids=lambda v: v.__name__ if isinstance(v, type) else "",
    )
    def test_composite_unique_constraints(self, model, columns):
        uniques = [
            tuple(c.name for c in uc.columns)
            for uc in model.__table__.constraints
            if isinstance(uc, UniqueConstraint)
        ]
        assert columns in uniques

    def test_user_email_unique_index(self):
        email = User.__table__.c.email
        assert email.unique is True
        assert email.index is True

    def test_content_fts_gin_index_defined(self):
        index = next(
            i for i in ContentChunk.__table__.indexes
            if i.name == "ix_content_chunks_content_fts"
        )
        assert index.dialect_options["postgresql"]["using"] == "gin"
        assert "to_tsvector('english', content)" in str(index.expressions[0])

    @pytest.mark.parametrize(
        "model,column,ondelete",
        [
            (Document, "user_id", "CASCADE"),
            (ContentChunk, "document_id", "CASCADE"),
            (Topic, "user_id", "CASCADE"),
            (Topic, "syllabus_document_id", "SET NULL"),
            (Topic, "parent_topic_id", "CASCADE"),
            (TopicContentMapping, "topic_id", "CASCADE"),
            (TopicContentMapping, "chunk_id", "CASCADE"),
            (Question, "topic_id", "CASCADE"),
            (QuizAttempt, "quiz_id", "CASCADE"),
            (Answer, "attempt_id", "CASCADE"),
            (Answer, "question_id", "CASCADE"),
            (RevisionPlan, "gap_report_id", "SET NULL"),
            (StudyActivity, "plan_id", "SET NULL"),
            (StudyActivity, "topic_id", "CASCADE"),
            (AssistantSession, "topic_id", "SET NULL"),
            (AssistantMessage, "session_id", "CASCADE"),
            (AuditLog, "user_id", "SET NULL"),
            (Classroom, "teacher_id", "CASCADE"),
            (ClassEnrollment, "class_id", "CASCADE"),
            (ClassEnrollment, "student_id", "CASCADE"),
        ],
        ids=lambda v: v.__name__ if isinstance(v, type) else str(v),
    )
    def test_foreign_key_ondelete_rules(self, model, column, ondelete):
        (fk,) = model.__table__.c[column].foreign_keys
        assert fk.ondelete == ondelete

    def test_enum_columns_store_values_not_names(self):
        role_type = User.__table__.c.role.type
        assert role_type.enums == ["student", "teacher", "admin"]
        assert role_type.native_enum is False
        assert role_type.length == 50

    def test_repr_includes_identifying_fields(self):
        user = make_user(role=UserRole.TEACHER)
        assert "student@example.com" in repr(user)
        topic = make_topic(user, hierarchy_level=2)
        assert "Calculus" in repr(topic) and "level=2" in repr(topic)


class TestDefaults:
    """Client-side defaults applied on flush."""

    def test_user_defaults(self, session):
        user = make_user()
        session.add(user)
        session.flush()
        assert isinstance(user.id, uuid.UUID)
        assert user.role is UserRole.STUDENT
        assert user.metadata_ == {}
        session.refresh(user)
        assert user.created_at is not None
        assert user.updated_at is not None

    def test_document_and_topic_defaults(self, session):
        user = make_user()
        doc = make_document(user)
        topic = make_topic(user)
        session.add_all([doc, topic])
        session.flush()
        assert doc.upload_status is UploadStatus.PROCESSING
        assert topic.importance == 1.0
        assert topic.hierarchy_level == 1

    def test_quiz_attempt_and_plan_defaults(self, session):
        user = make_user()
        quiz = make_quiz(user)
        attempt = QuizAttempt(quiz=quiz, user=user)
        plan = RevisionPlan(user=user, plan_data={}, total_time_minutes=60)
        session.add_all([attempt, plan])
        session.flush()
        assert attempt.status is AttemptStatus.IN_PROGRESS
        assert plan.status is PlanStatus.ACTIVE

    def test_each_instance_gets_its_own_metadata_dict(self, session):
        a, b = make_user("a@example.com"), make_user("b@example.com")
        session.add_all([a, b])
        session.flush()
        assert a.metadata_ is not b.metadata_


class TestConstraintEnforcement:
    """Constraints rejected by the database."""

    def test_duplicate_email_rejected(self, session):
        session.add(make_user("dup@example.com"))
        session.flush()
        session.add(make_user("dup@example.com"))
        with pytest.raises(IntegrityError):
            session.flush()

    @pytest.mark.parametrize("field", ["password_hash", "full_name"])
    def test_required_user_fields(self, session, field):
        user = make_user()
        setattr(user, field, None)
        session.add(user)
        with pytest.raises(IntegrityError):
            session.flush()

    def test_invalid_enum_value_rejected(self, session):
        session.add(make_user(role="superuser"))
        with pytest.raises(IntegrityError):
            session.flush()

    def test_enum_accepts_string_values(self, session):
        user = make_user(role="teacher")
        session.add(user)
        session.commit()
        session.expire_all()
        assert session.get(User, user.id).role is UserRole.TEACHER

    def test_negative_file_size_rejected(self, session):
        session.add(make_document(make_user(), file_size=-1))
        with pytest.raises(IntegrityError):
            session.flush()

    def test_duplicate_chunk_index_rejected(self, session):
        doc = make_document(make_user())
        session.add_all([make_chunk(doc, 0), make_chunk(doc, 0)])
        with pytest.raises(IntegrityError):
            session.flush()

    @pytest.mark.parametrize("importance", [-0.1, 1.1])
    def test_topic_importance_out_of_range_rejected(self, session, importance):
        session.add(make_topic(make_user(), importance=importance))
        with pytest.raises(IntegrityError):
            session.flush()

    @pytest.mark.parametrize("importance", [0.0, 0.5, 1.0])
    def test_topic_importance_boundaries_accepted(self, session, importance):
        session.add(make_topic(make_user(), importance=importance))
        session.flush()

    def test_topic_hierarchy_level_must_be_positive(self, session):
        session.add(make_topic(make_user(), hierarchy_level=0))
        with pytest.raises(IntegrityError):
            session.flush()

    def test_mapping_confidence_out_of_range_rejected(self, session):
        user = make_user()
        mapping = TopicContentMapping(
            topic=make_topic(user),
            chunk=make_chunk(make_document(user)),
            confidence_score=1.5,
            mapping_method=MappingMethod.SEMANTIC,
        )
        session.add(mapping)
        with pytest.raises(IntegrityError):
            session.flush()

    def _answer(self, session, **kw) -> Answer:
        user = make_user()
        question = make_question(user, make_topic(user))
        attempt = QuizAttempt(quiz=make_quiz(user), user=user)
        answer = Answer(attempt=attempt, question=question, student_answer="B", **kw)
        session.add(answer)
        return answer

    def test_unevaluated_answer_allows_null_scores(self, session):
        answer = self._answer(session)
        session.flush()
        assert answer.evaluation_score is None
        assert answer.evaluation_confidence is None

    @pytest.mark.parametrize(
        "field,value",
        [
            ("evaluation_score", 1.01),
            ("evaluation_score", -0.01),
            ("evaluation_confidence", 2.0),
        ],
    )
    def test_answer_scores_out_of_range_rejected(self, session, field, value):
        self._answer(session, **{field: value})
        with pytest.raises(IntegrityError):
            session.flush()

    def test_partial_credit_score_accepted(self, session):
        answer = self._answer(session, evaluation_score=0.5, evaluation_confidence=0.9)
        session.flush()
        assert answer.evaluation_score == 0.5

    def test_duplicate_answer_for_question_in_attempt_rejected(self, session):
        user = make_user()
        question = make_question(user, make_topic(user))
        attempt = QuizAttempt(quiz=make_quiz(user), user=user)
        session.add_all([
            Answer(attempt=attempt, question=question, student_answer="A"),
            Answer(attempt=attempt, question=question, student_answer="B"),
        ])
        with pytest.raises(IntegrityError):
            session.flush()

    def test_negative_plan_time_rejected(self, session):
        session.add(RevisionPlan(user=make_user(), plan_data={}, total_time_minutes=-5))
        with pytest.raises(IntegrityError):
            session.flush()

    def test_negative_activity_duration_rejected(self, session):
        user = make_user()
        session.add(StudyActivity(
            user=user,
            topic=make_topic(user),
            activity_type=ActivityType.STUDY,
            duration_minutes=-1,
        ))
        with pytest.raises(IntegrityError):
            session.flush()

    def test_foreign_key_to_missing_user_rejected(self, session):
        session.add(Topic(user_id=uuid.uuid4(), name="Orphan"))
        with pytest.raises(IntegrityError):
            session.flush()


# ---------------------------------------------------------------------------
# Relationship mappings
# ---------------------------------------------------------------------------


# (model, relationship, target model, back_populates, uselist)
RELATIONSHIPS = [
    (User, "documents", Document, "user", True),
    (User, "topics", Topic, "user", True),
    (User, "questions", Question, "user", True),
    (User, "quizzes", Quiz, "user", True),
    (User, "quiz_attempts", QuizAttempt, "user", True),
    (User, "gap_reports", GapReport, "user", True),
    (User, "revision_plans", RevisionPlan, "user", True),
    (User, "study_activities", StudyActivity, "user", True),
    (User, "assistant_sessions", AssistantSession, "user", True),
    (Document, "chunks", ContentChunk, "document", True),
    (Document, "topics", Topic, "syllabus_document", True),
    (ContentChunk, "topic_mappings", TopicContentMapping, "chunk", True),
    (Topic, "parent", Topic, "children", False),
    (Topic, "children", Topic, "parent", True),
    (Topic, "content_mappings", TopicContentMapping, "topic", True),
    (Topic, "questions", Question, "topic", True),
    (Topic, "study_activities", StudyActivity, "topic", True),
    (Topic, "assistant_sessions", AssistantSession, "topic", True),
    (Question, "answers", Answer, "question", True),
    (Quiz, "attempts", QuizAttempt, "quiz", True),
    (QuizAttempt, "answers", Answer, "attempt", True),
    (GapReport, "revision_plans", RevisionPlan, "gap_report", True),
    (RevisionPlan, "activities", StudyActivity, "plan", True),
    (AssistantSession, "messages", AssistantMessage, "session", True),
]


class TestRelationshipMappings:
    """Mapper-level relationship configuration."""

    @pytest.mark.parametrize(
        "model,name,target,back,uselist",
        RELATIONSHIPS,
        ids=[f"{m.__name__}.{n}" for m, n, *_ in RELATIONSHIPS],
    )
    def test_relationship_target_and_back_populates(
        self, model, name, target, back, uselist
    ):
        rel = inspect(model).relationships[name]
        assert rel.mapper.class_ is target
        assert rel.back_populates == back
        assert rel.uselist is uselist
        # The reverse side points back at this relationship
        reverse = inspect(target).relationships[back]
        assert reverse.back_populates == name

    @pytest.mark.parametrize(
        "model,name",
        [
            (User, "documents"),
            (User, "assistant_sessions"),
            (Document, "chunks"),
            (Topic, "children"),
            (Topic, "questions"),
            (Quiz, "attempts"),
            (QuizAttempt, "answers"),
            (AssistantSession, "messages"),
        ],
        ids=lambda v: v if isinstance(v, str) else v.__name__,
    )
    def test_owned_collections_cascade_delete_orphan(self, model, name):
        rel = inspect(model).relationships[name]
        assert rel.cascade.delete and rel.cascade.delete_orphan
        assert rel.passive_deletes is True

    @pytest.mark.parametrize(
        "model,name",
        [
            (Document, "topics"),
            (Topic, "assistant_sessions"),
            (GapReport, "revision_plans"),
            (RevisionPlan, "activities"),
        ],
        ids=lambda v: v if isinstance(v, str) else v.__name__,
    )
    def test_set_null_collections_do_not_cascade_delete(self, model, name):
        rel = inspect(model).relationships[name]
        assert not rel.cascade.delete
        assert not rel.cascade.delete_orphan

    def test_audit_log_has_no_relationships(self):
        assert len(inspect(AuditLog).relationships) == 0


class TestRelationshipBehaviour:
    """Relationship loading and ON DELETE behaviour in a real database."""

    def test_back_populates_sync_in_memory(self):
        user = make_user()
        doc = make_document(user)
        assert doc in user.documents
        topic = Topic(name="Child")
        parent = make_topic(user, "Parent")
        parent.children.append(topic)
        assert topic.parent is parent

    def test_topic_hierarchy_roundtrip(self, session):
        user = make_user()
        root = make_topic(user, "Mathematics")
        child = make_topic(user, "Calculus", hierarchy_level=2, parent=root)
        grandchild = make_topic(user, "Integration", hierarchy_level=3, parent=child)
        session.add(root)
        session.commit()
        session.expire_all()

        loaded = session.get(Topic, grandchild.id)
        assert loaded.parent.name == "Calculus"
        assert loaded.parent.parent.name == "Mathematics"
        assert loaded.parent.parent.parent is None
        assert [c.name for c in session.get(Topic, root.id).children] == ["Calculus"]

    def test_chunks_ordered_by_chunk_index(self, session):
        doc = make_document(make_user())
        for i in (2, 0, 1):
            make_chunk(doc, i)
        session.add(doc)
        session.commit()
        session.expire_all()
        assert [c.chunk_index for c in session.get(Document, doc.id).chunks] == [0, 1, 2]

    def test_deleting_user_cascades_to_owned_rows(self, session):
        user = make_user()
        doc = make_document(user)
        make_chunk(doc)
        topic = make_topic(user)
        make_question(user, topic)
        AssistantMessage(
            session=AssistantSession(user=user, topic=topic),
            role=MessageRole.USER,
            content="Explain",
        )
        session.add(user)
        session.commit()

        session.delete(user)
        session.commit()
        for model in (Document, ContentChunk, Topic, Question,
                      AssistantSession, AssistantMessage):
            assert session.scalars(select(model)).all() == [], model.__name__

    def test_deleting_parent_topic_cascades_to_children(self, session):
        user = make_user()
        root = make_topic(user, "Root")
        make_topic(user, "Child", hierarchy_level=2, parent=root)
        session.add(root)
        session.commit()

        session.delete(root)
        session.commit()
        assert session.scalars(select(Topic)).all() == []

    def test_deleting_topic_keeps_assistant_session(self, session):
        user = make_user()
        topic = make_topic(user)
        chat = AssistantSession(user=user, topic=topic)
        session.add(chat)
        session.commit()

        session.delete(topic)
        session.commit()
        session.expire_all()
        remaining = session.get(AssistantSession, chat.id)
        assert remaining is not None
        assert remaining.topic_id is None

    def test_deleting_syllabus_keeps_topics(self, session):
        user = make_user()
        doc = make_document(user)
        topic = make_topic(user, syllabus_document=doc)
        session.add(topic)
        session.commit()

        session.delete(doc)
        session.commit()
        session.expire_all()
        assert session.get(Topic, topic.id).syllabus_document_id is None

    def test_deleting_gap_report_and_plan_keeps_dependants(self, session):
        user = make_user()
        report = GapReport(
            user=user, report_data={}, weak_topic_ids=[],
            medium_topic_ids=[], strong_topic_ids=[],
        )
        plan = RevisionPlan(
            user=user, gap_report=report, plan_data={}, total_time_minutes=30,
            estimated_completion_date=date(2025, 1, 31),
        )
        activity = StudyActivity(
            user=user, plan=plan, topic=make_topic(user),
            activity_type=ActivityType.REVIEW,
        )
        session.add(activity)
        session.commit()

        session.delete(report)
        session.commit()
        session.expire_all()
        assert session.get(RevisionPlan, plan.id).gap_report_id is None

        session.delete(session.get(RevisionPlan, plan.id))
        session.commit()
        session.expire_all()
        assert session.get(StudyActivity, activity.id).plan_id is None

    def test_deleting_user_keeps_audit_log(self, session):
        user = make_user()
        session.add(user)
        session.flush()
        log = AuditLog(
            user_id=user.id,
            event_type=AuditLogType.USER_LOGIN,
            event_name="login",
        )
        session.add(log)
        session.commit()

        session.delete(user)
        session.commit()
        session.expire_all()
        assert session.get(AuditLog, log.id).user_id is None

    def test_quiz_attempt_answer_chain(self, session):
        user = make_user()
        question = make_question(user, make_topic(user))
        quiz = make_quiz(user, question_ids=[])
        attempt = QuizAttempt(quiz=quiz, user=user)
        Answer(attempt=attempt, question=question, student_answer="B")
        session.add(attempt)
        session.commit()
        session.expire_all()

        loaded = session.get(Quiz, quiz.id)
        (answer,) = loaded.attempts[0].answers
        assert answer.question.question_text == "What is 2 + 2?"
        assert answer.attempt.user.email == "student@example.com"


# ---------------------------------------------------------------------------
# JSONB field serialization
# ---------------------------------------------------------------------------


# (model, column, nullable)
JSONB_COLUMNS = [
    (User, "metadata", False),
    (Document, "metadata", False),
    (ContentChunk, "metadata", False),
    (Topic, "metadata", False),
    (Question, "options", True),
    (Question, "source_chunks", False),
    (Question, "citations", False),
    (Question, "metadata", False),
    (Quiz, "configuration", False),
    (Quiz, "question_ids", False),
    (Quiz, "metadata", False),
    (QuizAttempt, "metadata", False),
    (Answer, "evaluation_citations", True),
    (Answer, "partial_credit_details", True),
    (Answer, "metadata", False),
    (GapReport, "report_data", False),
    (GapReport, "weak_topic_ids", False),
    (GapReport, "medium_topic_ids", False),
    (GapReport, "strong_topic_ids", False),
    (GapReport, "metadata", False),
    (RevisionPlan, "plan_data", False),
    (RevisionPlan, "metadata", False),
    (StudyActivity, "metadata", False),
    (AssistantSession, "metadata", False),
    (AssistantMessage, "citations", True),
    (AssistantMessage, "metadata", False),
    (AuditLog, "inputs", True),
    (AuditLog, "outputs", True),
    (AuditLog, "confidence_scores", True),
    (AuditLog, "token_usage", True),
]


class TestJSONBColumns:
    """JSONB column definitions and PostgreSQL DDL."""

    @pytest.mark.parametrize(
        "model,column,nullable",
        JSONB_COLUMNS,
        ids=[f"{m.__name__}.{c}" for m, c, _ in JSONB_COLUMNS],
    )
    def test_column_is_jsonb(self, model, column, nullable):
        col = model.__table__.c[column]
        assert isinstance(col.type, JSONB)
        assert col.nullable is nullable

    def test_metadata_attribute_maps_to_metadata_column(self):
        # ``metadata`` is reserved by Declarative, so the attribute is ``metadata_``
        prop = inspect(User).attrs["metadata_"]
        assert prop.columns[0].name == "metadata"

    def test_postgresql_ddl_renders_jsonb_with_empty_object_default(self):
        ddl = str(CreateTable(User.__table__).compile(dialect=postgresql.dialect()))
        assert "metadata JSONB DEFAULT '{}'::jsonb NOT NULL" in ddl


class TestJSONBSerialization:
    """Round-trips of JSON values through the database."""

    def test_nested_object_with_unicode_roundtrip(self, session):
        data = {
            "preferences": {"theme": "dark", "languages": ["en", "हिन्दी"]},
            "score": 0.75,
            "count": 3,
            "active": True,
            "note": None,
            "emoji": "📚",
        }
        user = make_user(metadata_=data)
        session.add(user)
        session.commit()
        session.expire_all()
        assert session.get(User, user.id).metadata_ == data

    def test_question_options_citations_and_source_chunks(self, session):
        user = make_user()
        chunk_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
        options = {"A": "3", "B": "4", "C": "5", "D": "22"}
        citations = [
            {"document_id": str(uuid.uuid4()), "page": 4, "excerpt": "2 + 2 = 4"}
        ]
        question = make_question(
            user, make_topic(user),
            options=options, source_chunks=chunk_ids, citations=citations,
        )
        session.add(question)
        session.commit()
        session.expire_all()

        loaded = session.get(Question, question.id)
        assert loaded.options == options
        assert loaded.source_chunks == chunk_ids
        assert loaded.citations == citations

    def test_list_order_preserved(self, session):
        ids = [str(uuid.uuid4()) for _ in range(5)]
        quiz = make_quiz(make_user(), question_ids=ids, configuration={"count": 5})
        session.add(quiz)
        session.commit()
        session.expire_all()
        assert session.get(Quiz, quiz.id).question_ids == ids

    def test_complex_report_and_plan_payloads(self, session):
        user = make_user()
        report_data = {
            "topic_performances": [
                {"topic_id": "t1", "score": 0.35, "classification": "weak"},
                {"topic_id": "t2", "score": 0.9, "classification": "strong"},
            ],
            "trends": {"t1": [0.2, 0.3, 0.35]},
        }
        report = GapReport(
            user=user, report_data=report_data, weak_topic_ids=["t1"],
            medium_topic_ids=[], strong_topic_ids=["t2"],
        )
        plan_data = {"daily_schedules": [{"day": 1, "activities": ["study t1"]}]}
        plan = RevisionPlan(
            user=user, gap_report=report, plan_data=plan_data, total_time_minutes=45,
        )
        session.add(plan)
        session.commit()
        session.expire_all()

        loaded = session.get(RevisionPlan, plan.id)
        assert loaded.plan_data == plan_data
        assert loaded.gap_report.report_data == report_data
        assert loaded.gap_report.weak_topic_ids == ["t1"]
        assert loaded.gap_report.medium_topic_ids == []

    def test_nullable_jsonb_columns_accept_none(self, session):
        log = AuditLog(event_type=AuditLogType.GAP_ANALYZED, event_name="gap")
        session.add(log)
        session.commit()
        session.expire_all()
        loaded = session.get(AuditLog, log.id)
        assert loaded.inputs is None
        assert loaded.token_usage is None

    def test_reassigned_jsonb_value_is_persisted(self, session):
        user = make_user(metadata_={"v": 1})
        session.add(user)
        session.commit()

        user.metadata_ = {**user.metadata_, "v": 2}
        session.commit()
        session.expire_all()
        assert session.get(User, user.id).metadata_ == {"v": 2}

    def test_server_default_empty_object_when_column_omitted(self, session):
        # Raw SQL bypasses the client-side ``default=dict`` and ``role`` default,
        # so the database server defaults must fill them in.
        # (SQLite stores ``Uuid`` as 32-char hex.)
        session.execute(text(
            "INSERT INTO users (id, email, password_hash, full_name) "
            "VALUES (:id, 'sql@example.com', 'h', 'Sql')"
        ), {"id": uuid.uuid4().hex})
        session.commit()
        loaded = session.scalars(
            select(User).where(User.email == "sql@example.com")
        ).one()
        assert loaded.metadata_ == {}
        assert loaded.role is UserRole.STUDENT
