FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv
WORKDIR /app
# the app user cannot write bytecode, so compile it here or every start recompiles
ENV UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable && mkdir var && useradd --uid 10001 --no-create-home app && chown app var

USER app
ENV SHELFSIGNAL_HOME=/app/var PORT=8000
EXPOSE 8000
CMD ["/app/.venv/bin/shelfsignal", "serve", "--host", "0.0.0.0"]
