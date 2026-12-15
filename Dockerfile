# =============================================================================
# PA Agent Web Platform — Multi-Stage Qt-Free Production Image
# Stage 1: Build React 19 + Vite + Tailwind SPA bundle (web/dist)
# Stage 2: Slim Python 3.11 runtime installing ONLY .[web] (zero GUI/Qt libs)
# =============================================================================

# ── Stage 1: Frontend Build ──────────────────────────────────────────────────
FROM node:22-slim AS frontend-builder

WORKDIR /src/web

COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY web/ ./
RUN npm run build

# ── Stage 2: Qt-Free Python Web Runtime ──────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# Install only TLS certs and timezone data (strictly zero X11 / Qt libraries)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

# Copy package metadata, Qt-free source package, and read-only prompt assets
COPY pyproject.toml README.md ./
COPY pa_agent ./pa_agent
COPY prompt_engineering ./prompt_engineering

# Editable install keeps pa_agent.config.paths.PROJECT_ROOT rooted at /app
# so mounted /app/{config,records,experience,logs,trade_records} and /app/web/dist resolve directly.
# Default build stays strictly slim (.[web] only: zero PyTorch, zero GUI/Qt libs).
# Opt in to Kronos K-line forecasting with: --build-arg INSTALL_KRONOS=true
ARG INSTALL_KRONOS=false
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[web]" \
    && if [ "$INSTALL_KRONOS" = "true" ]; then \
         pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
         && pip install --no-cache-dir -e ".[web,kronos]"; \
       fi

# Copy compiled frontend SPA from Stage 1
COPY --from=frontend-builder /src/web/dist /app/web/dist

# Ensure persistent runtime mount directories exist with predictable layout
RUN mkdir -p \
    /app/config \
    /app/records/pending \
    /app/experience \
    /app/logs/scanner \
    /app/logs/backtest \
    /app/trade_records

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["pa-agent-web", "--host", "0.0.0.0", "--port", "8000"]
