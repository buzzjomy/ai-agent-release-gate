FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv/app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml readme.md ./
COPY app ./app
COPY tests/__init__.py ./tests/__init__.py
COPY tests/chaos/__init__.py ./tests/chaos/__init__.py
COPY tests/chaos/mock_upstream.py ./tests/chaos/mock_upstream.py

RUN pip install --no-cache-dir . && chown -R appuser:appuser /srv/app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "app.agent:app", "--host", "0.0.0.0", "--port", "8000"]
