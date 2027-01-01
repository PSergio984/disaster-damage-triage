FROM python:3.13-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups

FROM python:3.13-slim-trixie
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY models/model.onnx models/
COPY damage damage
COPY static static
COPY predict.py ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# No account needed: the service writes nothing under /app.
USER 10001:10001
EXPOSE 8000
# The shell reads $PORT, then exec hands over to uvicorn so stop signals reach it.
CMD ["sh", "-c", "exec uvicorn predict:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
