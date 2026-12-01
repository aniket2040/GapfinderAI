# GapFinder AI

GapFinder AI is a comprehensive educational platform that helps students identify knowledge gaps through AI-powered diagnostic quizzes, personalized gap analysis, and adaptive revision planning.

## Features

- **Material Upload & Processing**: Upload syllabus, notes, and past papers
- **Topic Mapping**: Automatic topic extraction and content mapping
- **Diagnostic Quiz Generation**: AI-generated questions grounded in your materials
- **Answer Evaluation**: Detailed feedback with semantic evaluation
- **Gap Analysis**: Identify weak, medium, and strong topics
- **Revision Planning**: Personalized study plans based on identified gaps
- **Topic Assistant**: Ask questions and get answers from your materials

## Technology Stack

- **Backend**: FastAPI, Python 3.11+
- **AI Orchestration**: LangGraph
- **Database**: PostgreSQL with asyncpg
- **Cache & Queue**: Redis, Celery
- **Vector Search**: Pinecone (or pgvector)
- **LLM**: OpenAI GPT-4
- **Storage**: MinIO (S3-compatible)

## Project Structure

```
.
├── src/
│   ├── api/              # FastAPI routes and endpoints
│   ├── core/             # Core configuration and logging
│   ├── domain/           # Domain models and business logic
│   ├── infrastructure/   # Database, storage, external services
│   ├── services/         # Application services
│   └── workflows/        # LangGraph AI workflows
├── tests/
│   ├── unit/            # Unit tests
│   └── integration/     # Integration tests
├── config/              # Configuration files
├── docker-compose.yml   # Local development environment
├── requirements.txt     # Python dependencies
└── .env.example        # Environment variables template

```

## Getting Started

### Prerequisites

- Python 3.11 or higher
- Docker and Docker Compose
- OpenAI API key (for LLM and embeddings)
- Pinecone API key (optional, for vector storage)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd gapfinder-ai
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Unix/MacOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your actual configuration values
   ```

5. **Start local services**
   ```bash
   docker-compose up -d
   ```

   This will start:
   - PostgreSQL (port 5432)
   - Redis (port 6379)
   - MinIO (ports 9000, 9001)
   - pgAdmin (port 5050)
   - Redis Commander (port 8081)

6. **Verify services**
   - PostgreSQL: `psql -h localhost -U postgres -d gapfinder`
   - Redis: `redis-cli ping`
   - MinIO Console: http://localhost:9001 (minioadmin/minioadmin)
   - pgAdmin: http://localhost:5050 (admin@gapfinder.com/admin)

### Running the Application

```bash
# Development mode with auto-reload
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

API will be available at: http://localhost:8000

API Documentation: http://localhost:8000/docs

API usage guide (getting started, authentication, workflows, examples for every endpoint): [docs/API_USAGE_GUIDE.md](docs/API_USAGE_GUIDE.md)

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_config.py
```

## Configuration

All configuration is managed through environment variables. See `.env.example` for all available options.

Key configuration areas:
- **Database**: PostgreSQL connection settings
- **Redis**: Cache and Celery broker settings
- **Storage**: MinIO/S3 configuration
- **AI/LLM**: OpenAI API keys and model settings
- **Vector DB**: Pinecone configuration
- **Security**: JWT tokens and password hashing
- **Logging**: Structured JSON logging configuration

## Development

### Project Layout

The project follows **Clean Architecture** principles:

- **Domain Layer** (`src/domain/`): Core business logic and entities
- **Application Layer** (`src/services/`): Use cases and orchestration
- **Infrastructure Layer** (`src/infrastructure/`): External dependencies
- **API Layer** (`src/api/`): HTTP endpoints and request/response handling
- **Workflows** (`src/workflows/`): LangGraph AI orchestration

### Code Style

```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

## Docker Services

### PostgreSQL
- **Port**: 5432
- **User**: postgres
- **Password**: postgres
- **Database**: gapfinder

### Redis
- **Port**: 6379
- **Mode**: Append-only persistence

### MinIO
- **API Port**: 9000
- **Console Port**: 9001
- **Credentials**: minioadmin/minioadmin
- **Bucket**: gapfinder-uploads

### pgAdmin
- **Port**: 5050
- **Email**: admin@gapfinder.com
- **Password**: admin

### Redis Commander
- **Port**: 8081

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
