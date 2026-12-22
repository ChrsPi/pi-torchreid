# syntax=docker/dockerfile:1

# Builder: install the locked dependencies and the package into /app/.venv.
FROM ghcr.io/astral-sh/uv:0.9-python3.12-trixie-slim AS builder

# A C compiler is only needed for the Cython ranking extension.
# The tmpfs mounts keep apt's package lists out of the image layers.
RUN --mount=type=tmpfs,target=/var/lib/apt/lists \
    apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev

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
    PI_TORCHREID_USE_CYTHON=1 PI_TORCHREID_FORCE_EXT=1 \
    uv sync --locked --no-editable


# Runtime: same Python and Debian release as the builder, without uv or the compiler.
FROM python:3.12-slim-trixie

# Both libraries are needed by opencv-python.
RUN --mount=type=tmpfs,target=/var/lib/apt/lists \
    apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64

# The home directory is world-writable so that "docker run --user" can cache weights in it.
ENV HOME=/home/app \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --home-dir /home/app --no-create-home app \
    && mkdir -p /home/app/.cache/torch \
    && chmod -R 1777 /home/app

WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY configs ./configs
COPY scripts ./scripts
COPY tools ./tools

USER app
CMD ["bash"]
