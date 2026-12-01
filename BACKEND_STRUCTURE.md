# GapFinder AI - Backend Structure

## Project Organization

All backend logic is organized under the `backend/` folder with the following structure:

```
backend/
├── __init__.py                 # Package initialization
├── main.py                     # FastAPI application entry point
│
├── core/                       # Core configuration and utilities
│   ├── __init__.py
│   ├── config.py              # Pydantic settings and configuration
│   └── logging.py             # Structured JSON logging setup
│
├── database/                   # Database layer
│   ├── __init__.py
│   ├── base.py               # SQLAlchemy base, engine, and session management
│   └── session.py            # Context managers and session utilities
│
├── models/                     # SQLAlchemy ORM models
│   ├── __init__.py
│   ├── user.py               # User model with authentication fields
│   ├── document.py           # Document and ContentChunk models
│   ├── topic.py              # Topic and TopicContentMapping models
│   ├── quiz.py               # Question, Quiz, QuizAttempt, Answer models
│   ├── analytics.py          # GapReport, RevisionPlan, StudyActivity models
│   ├── assistant.py          # AssistantSession and AssistantMessage models
│   └── audit.py              # AuditLog model for tracking
│
├── api/                        # API layer
│   ├── __init__.py
│   └── routes/               # API endpoint routes
│       ├── __init__.py
│       ├── auth.py           # Authentication endpoints
│       ├── materials.py      # Material upload endpoints
│       ├── quizzes.py        # Quiz management endpoints
│       ├── gaps.py           # Gap analysis endpoints
│       ├── plans.py          # Revision plan endpoints
│       ├── assistant.py      # Conversational assistant endpoints
│       ├── dashboard.py      # Progress dashboard endpoints
│       └── teacher.py        # Teacher analytics endpoints
│
├── services/                   # Business logic services
│   ├── __init__.py
│   ├── auth_service.py       # Authentication and authorization service
│   ├── material_service.py   # Material upload and processing service
│   ├── quiz_service.py       # Quiz management service
│   ├── evaluation_service.py # Answer evaluation service
│   ├── gap_service.py        # Gap analysis service
│   ├── plan_service.py       # Revision plan generation service
│   └── assistant_service.py  # Conversational assistant service
│
├── ai/                         # AI components and workflows
│   ├── __init__.py
│   ├── rag_engine.py         # RAG Engine implementation
│   ├── topic_mapper.py       # Topic Mapper implementation
│   ├── question_generator.py # Question Generator implementation
│   ├── answer_evaluator.py   # Answer Evaluator implementation
│   ├── gap_analyzer.py       # Gap Analyzer implementation
│   ├── plan_generator.py     # Plan Generator implementation
│   └── workflows/            # LangGraph workflows
│       ├── __init__.py
│       ├── topic_workflow.py      # Topic mapping workflow
│       ├── quiz_workflow.py       # Quiz generation workflow
│       ├── evaluation_workflow.py # Answer evaluation workflow
│       ├── gap_workflow.py        # Gap analysis workflow
│       ├── plan_workflow.py       # Revision planning workflow
│       └── assistant_workflow.py  # Conversational assistant workflow
│
└── infrastructure/             # Infrastructure components
    └── __init__.py

```

## Completed Components (Task 2.1-2.4)

### 1. Core Configuration (`core/`)
- ✅ **config.py** - Pydantic BaseSettings with all configuration
- ✅ **logging.py** - JSON structured logging setup

### 2. Database Layer (`database/`)
- ✅ **base.py** - Async SQLAlchemy engine, connection pooling, session management
- ✅ **session.py** - Context managers and session utilities
- ✅ **DatabaseManager** class with initialization, session creation, and table creation

### 3. Models (`models/`)
- ✅ **user.py** - User model with authentication fields and roles
- ✅ **document.py** - Document and ContentChunk models for RAG
- ✅ **topic.py** - Topic (hierarchical) and TopicContentMapping models
- ✅ **quiz.py** - Question, Quiz, QuizAttempt, and Answer models
- ✅ **analytics.py** - GapReport, RevisionPlan, StudyActivity models
- ✅ **assistant.py** - AssistantSession and AssistantMessage models
- ✅ **audit.py** - AuditLog model for AI transparency

### 4. Main Application
- ✅ **main.py** - FastAPI application with lifecycle management and health check

## Next Steps

The structure is ready for:
1. API route implementation (authentication, materials, quizzes, etc.)
2. Service layer implementation with business logic
3. AI component implementation (RAG, topic mapping, question generation, etc.)
4. LangGraph workflow orchestration
5. Database migration setup with Alembic

## Configuration Files

- `.env.example` - Environment variable template
- `requirements.txt` - Python dependencies (needs to be created)
- `pyproject.toml` - Project metadata (already exists)
- `docker-compose.yml` - Database and infrastructure services (already exists)

## Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env

# Run database migrations (after Alembic setup)
alembic upgrade head

# Start the application
python -m backend.main

# Or using uvicorn directly
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
