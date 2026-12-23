# Train in the first stage, so the image always holds a model built from the code beside it.
FROM python:3.12-slim AS train
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra train
COPY data data
RUN uv run --no-sync python -m promotion.train

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra api
COPY --from=train /app/artifacts artifacts
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD [".venv/bin/uvicorn", "promotion.api:app", "--host", "0.0.0.0", "--port", "8000"]
