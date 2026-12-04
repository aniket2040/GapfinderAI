# syntax=docker/dockerfile:1.7
# GapFinder AI frontend image (Vite build served by nginx). Build context is the repo root.
# Build: docker build -f frontend/Dockerfile --build-arg VITE_API_BASE_URL=https://app.example.com -t gapfinder-frontend .
FROM node:20-alpine AS build
WORKDIR /app
COPY frontend-sdk ./frontend-sdk
COPY frontend/package.json frontend/package-lock.json ./frontend/
WORKDIR /app/frontend
RUN npm ci
COPY frontend ./
# Vite bakes this into the bundle at build time. Use the public origin browsers use.
ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build
FROM nginx:1.27-alpine AS runtime
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/frontend/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
