"""Database models for GapFinder AI."""

from backend.models.user import User
from backend.models.document import Document, ContentChunk
from backend.models.topic import Topic, TopicContentMapping
from backend.models.quiz import Question, Quiz, QuizAttempt, Answer
from backend.models.analytics import GapReport, RevisionPlan, StudyActivity
from backend.models.assistant import AssistantSession, AssistantMessage
from backend.models.audit import AuditLog
from backend.models.classroom import ClassEnrollment, Classroom


__all__ = [
    "User",
    "Document",
    "ContentChunk",
    "Topic",
    "TopicContentMapping",
    "Question",
    "Quiz",
    "QuizAttempt",
    "Answer",
    "GapReport",
    "RevisionPlan",
    "StudyActivity",
    "AssistantSession",
    "AssistantMessage",
    "AuditLog",
    "Classroom",
    "ClassEnrollment",
]
