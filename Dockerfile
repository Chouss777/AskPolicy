FROM ghcr.io/astral-sh/uv:0.13.7 AS uv
FROM python:3.11-slim AS runtime
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
RUN useradd --create-home --uid 10001 askpolicy && mkdir -p /app/data /app/indexes && chown -R askpolicy:askpolicy /app
COPY --chown=askpolicy:askpolicy src ./src
COPY --chown=askpolicy:askpolicy ui ./ui
COPY --chown=askpolicy:askpolicy .streamlit ./.streamlit
USER askpolicy
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app/src
CMD ["uvicorn", "askpolicy.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
