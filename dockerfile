FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    CONFIG_FILE=/app/conf/conf.yaml

# The server runs as this user. Match your host user when bind-mounting
# directories: docker build --build-arg APP_UID=$(id -u) .
ARG APP_UID=1000

WORKDIR /app

# Base dependencies
RUN apt-get update -o Acquire::Retries=5 \
 && apt-get install -y --no-install-recommends \
      ffmpeg git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid "${APP_UID}" --shell /usr/sbin/nologin app \
 && chown app:app /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /uvx /usr/local/bin/

# Install deps (cache-friendly)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Copy source & install project
COPY --chown=app:app . /app
RUN uv pip install --no-deps .

# The web UI lives in a git submodule; an image without it serves nothing.
RUN test -f frontend/index.html || { \
      echo "ERROR: frontend/ is empty. Run: git submodule update --init --recursive" >&2; \
      exit 1; }

# Directories the server writes to, including the volume mount points
RUN mkdir -p conf models cache logs chat_history \
 && chown app:app conf models cache logs chat_history

# Startup script
RUN printf '%s\n' \
  '#!/usr/bin/env sh' \
  'set -eu' \
  '' \
  'mkdir -p /app/conf /app/models' \
  '' \
  'if [ ! -w /app/models ]; then' \
  '  echo "WARNING: /app/models is not writable by uid $(id -u); model downloads will fail."' \
  '  echo "Fix with: chown -R $(id -u) <your models directory or volume>"' \
  'fi' \
  '' \
  '# 1) conf.yaml (required)' \
  'if [ -f "/app/conf/conf.yaml" ]; then' \
  '  echo "Using user-provided conf.yaml"' \
  '  ln -sf /app/conf/conf.yaml /app/conf.yaml' \
  'else' \
  '  echo "ERROR: conf.yaml is required."' \
  '  echo "Please mount your config dir to /app/conf"' \
  '  exit 1' \
  'fi' \
  '' \
  '# 2) model_dict.json (optional)' \
  'if [ -f "/app/conf/model_dict.json" ]; then' \
  '  ln -sf /app/conf/model_dict.json /app/model_dict.json' \
  'fi' \
  '' \
  '# 3) live2d-models' \
  'if [ -d "/app/conf/live2d-models" ]; then' \
  '  rm -rf /app/live2d-models && ln -s /app/conf/live2d-models /app/live2d-models' \
  'fi' \
  '' \
  '# 4) characters' \
  'if [ -d "/app/conf/characters" ]; then' \
  '  rm -rf /app/characters && ln -s /app/conf/characters /app/characters' \
  'fi' \
  '' \
  '# 5) avatars' \
  'if [ -d "/app/conf/avatars" ]; then' \
  '  rm -rf /app/avatars && ln -s /app/conf/avatars /app/avatars' \
  'fi' \
  '' \
  '# 6) backgrounds' \
  'if [ -d "/app/conf/backgrounds" ]; then' \
  '  rm -rf /app/backgrounds && ln -s /app/conf/backgrounds /app/backgrounds' \
  'fi' \
  '' \
  '# 7) start app with the environment built into the image (works offline)' \
  'export PATH="/app/.venv/bin:$PATH"' \
  'exec python run_server.py' \
  > /usr/local/bin/start-app && chmod +x /usr/local/bin/start-app

# Volumes
VOLUME ["/app/conf", "/app/models"]

# conf.yaml must set system_config.host to 0.0.0.0 for the port to be reachable.
EXPOSE 12393

USER app

CMD ["/usr/local/bin/start-app"]
