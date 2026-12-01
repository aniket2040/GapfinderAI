"""Setup validation script"""
import os
from pathlib import Path
from typing import List, Tuple

# Define expected structure
EXPECTED_STRUCTURE = {
    "directories": [
        "src",
        "src/api",
        "src/core",
        "src/domain",
        "src/infrastructure",
        "src/services",
        "src/workflows",
        "tests",
        "tests/unit",
        "tests/integration",
        "config",
    ],
    "files": [
        # Root files
        "requirements.txt",
        "docker-compose.yml",
        ".env.example",
        ".gitignore",
        "README.md",
        "SETUP.md",
        "Makefile",
        "pytest.ini",
        "pyproject.toml",
        "init-db.sql",
        # Source files
        "src/__init__.py",
        "src/main.py",
        "src/core/__init__.py",
        "src/core/config.py",
        "src/core/logging.py",
        "src/api/__init__.py",
        "src/domain/__init__.py",
        "src/infrastructure/__init__.py",
        "src/services/__init__.py",
        "src/workflows/__init__.py",
        # Test files
        "tests/__init__.py",
        "tests/unit/__init__.py",
        "tests/unit/test_config.py",
        "tests/unit/test_logging.py",
        "tests/integration/__init__.py",
        # Config files
        "config/__init__.py",
    ]
}

# Core dependencies to check
CORE_DEPENDENCIES = [
    "fastapi",
    "uvicorn",
    "langgraph",
    "langchain",
    "sqlalchemy",
    "asyncpg",
    "alembic",
    "pydantic",
    "pydantic-settings",
    "python-jose",
    "passlib",
    "redis",
    "celery",
    "sentence-transformers",
    "pinecone-client",
    "pypdf2",
    "python-docx",
    "pdfplumber",
    "python-json-logger",
    "pytest",
    "pytest-asyncio",
    "pytest-cov",
]


def check_structure() -> Tuple[List[str], List[str]]:
    """Check if all expected directories and files exist"""
    missing_items = []
    found_items = []
    
    # Check directories
    for directory in EXPECTED_STRUCTURE["directories"]:
        path = Path(directory)
        if path.exists() and path.is_dir():
            found_items.append(f"✓ Directory: {directory}")
        else:
            missing_items.append(f"✗ Missing directory: {directory}")
    
    # Check files
    for file in EXPECTED_STRUCTURE["files"]:
        path = Path(file)
        if path.exists() and path.is_file():
            found_items.append(f"✓ File: {file}")
        else:
            missing_items.append(f"✗ Missing file: {file}")
    
    return found_items, missing_items


def check_dependencies() -> Tuple[List[str], List[str]]:
    """Check if core dependencies are listed in requirements.txt"""
    found_deps = []
    missing_deps = []
    
    try:
        with open("requirements.txt", "r") as f:
            requirements_content = f.read().lower()
        
        for dep in CORE_DEPENDENCIES:
            if dep.lower() in requirements_content:
                found_deps.append(f"✓ {dep}")
            else:
                missing_deps.append(f"✗ {dep}")
    except FileNotFoundError:
        return [], ["✗ requirements.txt not found"]
    
    return found_deps, missing_deps


def check_docker_services() -> List[str]:
    """Check Docker Compose configuration"""
    services = []
    
    try:
        with open("docker-compose.yml", "r") as f:
            docker_content = f.read()
        
        expected_services = ["postgres", "redis", "minio", "pgadmin", "redis-commander"]
        
        for service in expected_services:
            if service in docker_content:
                services.append(f"✓ Docker service: {service}")
            else:
                services.append(f"✗ Missing service: {service}")
    except FileNotFoundError:
        return ["✗ docker-compose.yml not found"]
    
    return services


def validate_configuration() -> None:
    """Validate that configuration can be loaded"""
    try:
        from src.core.config import settings
        return [
            "✓ Configuration module loads successfully",
            f"✓ App Name: {settings.app_name}",
            f"✓ App Version: {settings.app_version}",
            f"✓ Database URL configured: {bool(settings.database_url)}",
            f"✓ Redis configured: {settings.redis_host}:{settings.redis_port}",
        ]
    except Exception as e:
        return [f"✗ Configuration validation failed: {str(e)}"]


def main():
    """Run all validation checks"""
    print("=" * 70)
    print("GapFinder AI - Project Setup Validation")
    print("=" * 70)
    print()
    
    # Check structure
    print("📁 Project Structure Check:")
    print("-" * 70)
    found_items, missing_items = check_structure()
    
    if missing_items:
        print("Missing items:")
        for item in missing_items:
            print(f"  {item}")
        print()
    
    print(f"Found: {len(found_items)} items")
    print(f"Missing: {len(missing_items)} items")
    print()
    
    # Check dependencies
    print("📦 Dependencies Check:")
    print("-" * 70)
    found_deps, missing_deps = check_dependencies()
    
    if missing_deps:
        print("Missing dependencies:")
        for dep in missing_deps:
            print(f"  {dep}")
        print()
    
    print(f"Found: {len(found_deps)} dependencies")
    print(f"Missing: {len(missing_deps)} dependencies")
    print()
    
    # Check Docker services
    print("🐳 Docker Services Check:")
    print("-" * 70)
    docker_services = check_docker_services()
    for service in docker_services:
        print(f"  {service}")
    print()
    
    # Validate configuration
    print("⚙️  Configuration Check:")
    print("-" * 70)
    config_checks = validate_configuration()
    for check in config_checks:
        print(f"  {check}")
    print()
    
    # Summary
    print("=" * 70)
    print("Summary:")
    print("=" * 70)
    
    total_checks = len(found_items) + len(found_deps) + len(docker_services) + len(config_checks)
    total_issues = len(missing_items) + len(missing_deps)
    
    if total_issues == 0:
        print("✅ All checks passed! Project foundation is complete.")
        print()
        print("Next steps:")
        print("  1. Copy .env.example to .env and configure your API keys")
        print("  2. Install dependencies: pip install -r requirements.txt")
        print("  3. Start Docker services: docker-compose up -d")
        print("  4. Run tests: pytest")
        print("  5. Start development server: uvicorn src.main:app --reload")
    else:
        print(f"⚠️  Found {total_issues} issues that need attention.")
        print("Please review the missing items above.")
    
    print()


if __name__ == "__main__":
    main()
