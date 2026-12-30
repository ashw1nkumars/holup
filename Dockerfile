# holup serve in a container. Build from this checkout, or from PyPI:
#   docker build -t holup-serve .
#   docker build -t holup-serve --build-arg HOLUP_VERSION=0.3.0 .
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS build
ARG HOLUP_VERSION=
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/holup
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN if [ -n "$HOLUP_VERSION" ]; then \
      /opt/holup/bin/pip install "holup==$HOLUP_VERSION"; \
    else \
      /opt/holup/bin/pip install .; \
    fi

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
COPY --from=build /opt/holup /opt/holup
RUN useradd --system --uid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin holup
ENV PATH=/opt/holup/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/nonexistent
USER 10001:10001
WORKDIR /tmp
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3).read()"]
ENTRYPOINT ["holup", "serve", "--host", "0.0.0.0", "--port", "8080", "--temp-dir", "/tmp"]
