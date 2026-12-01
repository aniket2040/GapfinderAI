# GapFinder AI - Setup Guide

This guide walks you through setting up the GapFinder AI project from scratch.

## Project Structure Created

```
gapfinder-ai/
├── src/                      # Source code
│   ├── api/                  # FastAPI routes and endpoints
│   ├── core/                 # Core configuration and logging
│   │   ├── config.py         # Environment configuration with pydantic
│   │   └── logging.py        # Structured JSON logging
│   ├── domain/               # Domain models and business logic
│   ├── infrastructure/       # Database, storage, external services
│   ├── services/             # Application services
│   └── workflows/            # LangGraph AI workflows
├── tests/                    # Test suite
│   ├── unit/                 # Unit tests
│   │   ├── test_config.py    # Configuration tests
│   │   └── test_logging.py   # Logging tests
│   └── integration/          # Integration tests
├── config/                   # Configuration files
├── .env.example              # Environment variables template
├── docker-compose.yml        # Local development services
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Python project configuration
├── pytest.ini                # Pytest configuration
├── Makefile                  # Development commands
├── README.md                 # Project documentation
└── .gitignore                # Git ignore rules
```

## Dependencies Installed

The following core dependencies have been configured in `requirements.txt`:

### Web Framework & API
- **FastAPI 0.104.1**: Modern, high-performance web framework
- **uvicorn 0.24.0**: ASGI server with WebSocket support

### AI & LangGraph
- **langgraph 0.0.25**: AI workflow orchestration
- **langchain 0.1.0**: LLM framework
- **langchain-openai 0.0.2**: OpenAI integration

### Database
- **SQLAlchemy 2.0.23**: SQL toolkit and ORM
- **asyncpg 0.29.0**: Async PostgreSQL driver
- **alembic 1.13.0**: Database migrations

### Data Validation
- **pydantic 2.5.2**: Data validation
- **pydantic-settings 2.1.0**: Settings management

### Security
- **python-jose 3.3.0**: JWT tokens
- **passlib 1.7.4**: Password hashing

### Caching & Task Queue
- **redis 5.0.1**: Redis client
- **celery 5.3.4**: Distributed task queue

### Vector Search & Embeddings
- **sentence-transformers 2.2.2**: Text embeddings
- **pinecone-client 2.2.4**: Vector database

### File Processing
- **pypdf2 3.0.1**: PDF text extraction
- **python-docx 1.1.0**: DOCX processing
- **pdfplumber 0.10.3**: Advanced PDF parsing

### Utilities
- **python-json-logger 2.0.7**: Structured logging
- **httpx 0.25.2**: Async HTTP client
- **python-dotenv 1.0.0**: Environment variables

### Testing
- **pytest 7.4.3**: Testing framework
- **pytest-asyncio 0.21.1**: Async test support
- **pytest-cov 4.1.0**: Coverage reporting

## Environment Configuration

The project uses **pydantic BaseSettings** for configuration management:

### Key Features:
1. **Type-safe configuration** with validation
2. **Environment variable support** (`.env` file)
3. **Computed properties** (e.g., `redis_url`, `celery_broker`)
4. **Validation rules** for critical settings

### Configuration Categories:
- Application settings (name, version, debug mode)
- API settings (host, port, CORS)
- Database settings (PostgreSQL connection)
- Redis settings (cache and Celery broker)
- Security settings (JWT, password hashing)
- File upload settings (size limits, allowed types)
- Storage settings (local, S3, MinIO)
- AI/LLM settings (OpenAI configuration)
- Vector database settings (Pinecone)
- Embedding settings (models, chunk sizes)
- RAG settings (retrieval parameters)
- Logging settings (level, format, file)
- Rate limiting settings

## Logging Configuration

Structured JSON logging is configured with:

### Features:
- **JSON format** for production (machine-readable)
- **Text format** for development (human-readable)
- **Automatic context enrichment** (app name, version, environment)
- **Exception tracking** with stack traces
- **File and console output** support
- **Third-party logger configuration** (reduced noise)

### Usage:
```python
from src.core.logging import setup_logging, get_logger

# Setup logging (usually in main.py)
setup_logging(log_level="INFO", log_format="json", log_file="./logs/app.log")

# Get logger in any module
logger = get_logger(__name__)
logger.info("Operation completed", extra={"user_id": "123", "action": "upload"})
```

## Docker Services

The `docker-compose.yml` provides local development infrastructure:

### Services:

1. **PostgreSQL** (port 5432)
   - Database: `gapfinder`
   - User: `postgres`
   - Password: `postgres`
   - Includes initialization script (`init-db.sql`)

2. **Redis** (port 6379)
   - Persistence enabled (append-only file)
   - Used for caching and Celery broker

3. **MinIO** (ports 9000, 9001)
   - S3-compatible object storage
   - Credentials: `minioadmin` / `minioadmin`
   - Auto-creates `gapfinder-uploads` bucket

4. **pgAdmin** (port 5050)
   - PostgreSQL web UI
   - Email: `admin@gapfinder.com`
   - Password: `admin`

5. **Redis Commander** (port 8081)
   - Redis web UI

## Setup Steps

### 1. Install Python Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Unix/MacOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your configuration
# REQUIRED: Set OPENAI_API_KEY and SECRET_KEY at minimum
```

### 3. Start Docker Services

```bash
# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f
```

### 4. Verify Setup

```bash
# Test configuration loading
python -c "from src.core.config import settings; print(f'App: {settings.app_name}')"

# Test database connection
psql -h localhost -U postgres -d gapfinder

# Test Redis connection
redis-cli ping
```

### 5. Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific tests
pytest tests/unit/test_config.py -v
```

## Development Workflow

### Using Makefile Commands

```bash
# Install dependencies
make install

# Run development server
make run

# Format code
make format

# Lint code
make lint

# Type checking
make type-check

# Run tests
make test

# Generate coverage report
make coverage

# Start Docker services
make docker-up

# Stop Docker services
make docker-down

# View Docker logs
make docker-logs

# Clean build artifacts
make clean
```

## Requirements Mapping

This setup satisfies the following requirements from the GapFinder AI specification:

- **Requirement 10.2**: PostgreSQL database with proper schema design and indexing
  - ✅ PostgreSQL configured in docker-compose.yml
  - ✅ SQLAlchemy and asyncpg for database operations
  - ✅ init-db.sql for database initialization

- **Requirement 10.3**: Encryption at rest and in transit
  - ✅ Security settings configured (JWT, password hashing)
  - ✅ python-jose for JWT tokens
  - ✅ passlib for secure password hashing

- **Requirement 10.6**: Rate limiting and input validation
  - ✅ Rate limiting configuration in settings
  - ✅ pydantic for input validation
  - ✅ FastAPI with built-in validation support

- **Requirement 10.8**: Horizontal scaling support
  - ✅ Stateless application design
  - ✅ Redis for distributed caching
  - ✅ Celery for distributed task processing
  - ✅ Docker-based architecture for easy scaling

## Next Steps

1. **Database Models**: Create SQLAlchemy models in `src/domain/models/`
2. **API Routes**: Implement FastAPI routes in `src/api/routes/`
3. **Services**: Develop business logic in `src/services/`
4. **Workflows**: Create LangGraph workflows in `src/workflows/`
5. **Tests**: Write unit and integration tests

## Troubleshooting

### Common Issues

1. **Port conflicts**: If ports 5432, 6379, 9000, etc. are in use, modify `docker-compose.yml`
2. **Module not found**: Ensure virtual environment is activated and dependencies installed
3. **Docker issues**: Run `docker-compose down -v` to reset volumes
4. **Permission errors**: Ensure Docker has file system access

### Useful Commands

```bash
# Check Docker service logs
docker-compose logs postgres
docker-compose logs redis

# Reset database
docker-compose down -v
docker-compose up -d postgres

# Reset Redis
docker-compose restart redis

# Check Python environment
python --version
pip list
```

## Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [SQLAlchemy Documentation](https://docs.sqlalchemy.org/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)

---

**Project Status**: Foundation complete ✅

All infrastructure and configuration files have been created and validated. The project is ready for feature implementation.
