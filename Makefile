.PHONY: help install dev-install test coverage lint format clean docker-up docker-down docker-logs

help:
	@echo "GapFinder AI - Makefile Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install      - Install production dependencies"
	@echo "  make dev-install  - Install development dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make run          - Run development server"
	@echo "  make format       - Format code with black"
	@echo "  make lint         - Lint code with flake8"
	@echo "  make type-check   - Type check with mypy"
	@echo ""
	@echo "Testing:"
	@echo "  make test         - Run all tests"
	@echo "  make test-unit    - Run unit tests only"
	@echo "  make coverage     - Run tests with coverage report"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-up    - Start all docker services"
	@echo "  make docker-down  - Stop all docker services"
	@echo "  make docker-logs  - View docker logs"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean        - Remove cache and build files"

install:
	pip install -r requirements.txt

dev-install: install
	pip install pytest pytest-asyncio pytest-cov black flake8 mypy

run:
	uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

format:
	black src/ tests/

lint:
	flake8 src/ tests/ --max-line-length=100 --extend-ignore=E203,W503

type-check:
	mypy src/

test:
	pytest

test-unit:
	pytest tests/unit/

coverage:
	pytest --cov=src --cov-report=html --cov-report=term

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf build/
	rm -rf dist/
