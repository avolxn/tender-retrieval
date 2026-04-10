FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md /app/
COPY src /app/src

RUN uv pip install --system .

CMD ["uvicorn", "tender.api:app", "--host", "0.0.0.0", "--port", "8000"]
