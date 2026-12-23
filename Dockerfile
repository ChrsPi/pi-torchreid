# syntax=docker/dockerfile:1

# Builder: install the locked dependencies and the package into /app/.venv.
FROM ghcr.io/astral-sh/uv:0.9-python3.12-trixie-slim AS builder

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, so that code changes do not reinstall PyTorch.
# On Linux x86_64 the locked PyTorch wheels pull in the CUDA libraries.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable


# Runtime: same Python and Debian release as the builder, without uv.
FROM python:3.12-slim-trixie

# The home directory is world-writable so that "docker run --user" can cache weights in it.
ENV HOME=/home/app \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --home-dir /home/app --no-create-home app \
    && mkdir -p /home/app/.cache/torch /home/app/.cache/huggingface/hub \
    && chmod -R 1777 /home/app

WORKDIR /app
COPY --from=builder /app/.venv ./.venv

USER app
CMD ["bash"]
