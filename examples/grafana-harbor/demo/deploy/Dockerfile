# The replay: TracePress and play.py, at the locked versions (a recording holds pickled rows).
# The recording is mounted.
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
ENV PATH=/app/.venv/bin:$PATH
COPY examples/grafana-harbor/demo/play.py ./
