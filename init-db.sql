-- GapFinder AI - Database Initialization Script

-- Enable required PostgreSQL extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";
CREATE EXTENSION IF NOT EXISTS "btree_gin";

-- Enable pgvector extension for vector similarity search (if available)
-- CREATE EXTENSION IF NOT EXISTS "vector";

-- Create application schema (optional, using public for now)
-- CREATE SCHEMA IF NOT EXISTS gapfinder;

-- Set search path
-- SET search_path TO gapfinder, public;

-- Create a sample database comment
COMMENT ON DATABASE gapfinder IS 'GapFinder AI Application Database';
