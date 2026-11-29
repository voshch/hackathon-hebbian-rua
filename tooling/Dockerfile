FROM ghcr.io/astral-sh/uv:0.9.5 AS uv

FROM ubuntu:24.04

ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git curl ca-certificates libegl1 libgl1 libgles2 libosmesa6 \
        libglib2.0-0 ffmpeg procps less \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

ARG NODE_VERSION=22.22.2

RUN arch="$(dpkg --print-architecture | sed 's/amd64/x64/')" \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${arch}.tar.gz" \
        | tar -xz -C /usr/local --strip-components=1 --exclude='*.md' --exclude=LICENSE

RUN userdel -r ubuntu 2>/dev/null || true \
    && (getent group ${USER_GID} >/dev/null || groupadd -g ${USER_GID} dev) \
    && useradd -m -s /bin/bash -u ${USER_UID} -g ${USER_GID} dev \
    && mkdir -p /home/dev/venv /home/dev/.cache/huggingface /home/dev/.config /home/dev/.local/share/uv /workspace \
    && chown -R ${USER_UID}:${USER_GID} /home/dev /workspace

ENV UV_PROJECT_ENVIRONMENT=/home/dev/venv \
    UV_CACHE_DIR=/home/dev/.cache/uv \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/home/dev/.local/share/uv/python \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PATH=/home/dev/venv/bin:$PATH

USER dev
WORKDIR /workspace

RUN uv python install 3.13

RUN npx --yes skills add Hebbian-Robotics/rua-hackathon-skill --skill rua-hackathon-setup -g -a claude-code -y

RUN printf '%s\n' '[ -f /workspace/tooling/bashrc ] && . /workspace/tooling/bashrc' >> /home/dev/.bashrc

CMD ["sleep", "infinity"]
