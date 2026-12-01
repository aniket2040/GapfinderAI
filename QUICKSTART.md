# GapFinder AI - Quick Start Guide

Get up and running with GapFinder AI in 5 minutes!

## Prerequisites

- Python 3.11+ installed
- Docker and Docker Compose installed
- Git installed

## Quick Setup (5 Steps)

### 1. Setup Python Environment

```bash
# Create and activate virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and set at minimum:
# - SECRET_KEY (generate a random string)
# - OPENAI_API_KEY (your OpenAI API key)
```

**Generate a secure SECRET_KEY:**
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 3. Start Infrastructure Services

```bash
# Start PostgreSQL, Redis, MinIO, and admin UIs
docker-compose up -d

# Verify services are running
docker-compose ps
```

You should see:
- ✅ gapfinder-postgres (PostgreSQL database)
- ✅ gapfinder-redis (Redis cache)
- ✅ gapfinder-minio (Object storage)
- ✅ gapfinder-pgadmin (Database UI)
- ✅ gapfinder-redis-commander (Redis UI)

### 4. Verify Setup

```bash
# Run the validation script
python validate_setup.py
```

Expected output: `✅ All checks passed!`

### 5. Start the Application

```bash
# Development mode (with auto-reload)
uvicorn src.main:app --reload

# Or use the Makefile
make run
```

The application will start at: **http://localhost:8000**

## Access Points

Once running, you can access:

| Service | URL | Credentials |
|---------|-----|-------------|
| **API** | http://localhost:8000 | - |
| **API Docs (Swagger)** | http://localhost:8000/api/v1/docs | - |
| **API Docs (ReDoc)** | http://localhost:8000/api/v1/redoc | - |
| **Health Check** | http://localhost:8000/health | - |
| **pgAdmin** | http://localhost:5050 | admin@gapfinder.com / admin |
| **Redis Commander** | http://localhost:8081 | - |
| **MinIO Console** | http://localhost:9001 | minioadmin / minioadmin |

## Quick Test

Test that everything works:

```bash
# Check API health
curl http://localhost:8000/health

# Or open in browser
start http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "app_name": "GapFinder AI",
  "version": "0.1.0",
  "environment": "development"
}
```

## Run Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# View coverage report
start htmlcov/index.html
```

## Development Workflow

### Common Commands

```bash
# Format code
make format

# Lint code
make lint

# Type check
make type-check

# Run tests
make test

# View Docker logs
make docker-logs

# Stop all services
make docker-down

# Clean build artifacts
make clean
```

### Project Structure

```
src/
├── main.py              # Application entry point ✨
├── core/
│   ├── config.py        # Settings & configuration ⚙️
│   └── logging.py       # Logging setup 📝
├── api/                 # API routes (TODO) 🚀
├── domain/              # Domain models (TODO) 📊
├── services/            # Business logic (TODO) 💼
├── workflows/           # LangGraph workflows (TODO) 🤖
└── infrastructure/      # External services (TODO) 🔌
```

## Troubleshooting

### Port Already in Use

If you get "port already in use" errors:

```bash
# Check what's using the port
# Windows:
netstat -ano | findstr :8000

# macOS/Linux:
lsof -i :8000

# Change the port in .env:
API_PORT=8001
```

### Docker Issues

```bash
# Reset Docker services
docker-compose down -v
docker-compose up -d

# Check Docker logs
docker-compose logs postgres
docker-compose logs redis
```

### Module Not Found

```bash
# Ensure virtual environment is activated
# You should see (venv) in your prompt

# Reinstall dependencies
pip install -r requirements.txt
```

### Configuration Issues

```bash
# Test configuration loading
python -c "from src.core.config import settings; print(settings.app_name)"

# Should output: GapFinder AI
```

## Next Steps

Now that your environment is set up:

1. **Explore the API**: Visit http://localhost:8000/docs
2. **Read the docs**: See `docs/API_USAGE_GUIDE.md`
3. **Run the tests**: `pytest`
4. **Write tests**: Add tests in `tests/`

## Useful Resources

- **FastAPI Tutorial**: https://fastapi.tiangolo.com/tutorial/
- **LangGraph Guide**: https://langchain-ai.github.io/langgraph/
- **Pydantic Docs**: https://docs.pydantic.dev/
- **SQLAlchemy Docs**: https://docs.sqlalchemy.org/

## Need Help?

- Check `SETUP.md` for detailed setup instructions
- Check `README.md` for full project documentation
- See `BACKEND_STRUCTURE.md` for the code layout

