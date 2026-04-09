FROM python:3.12-slim

WORKDIR /app

# System dependencies for matplotlib (Agg backend)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY stm_sim/ stm_sim/
COPY stm_web/ stm_web/

RUN pip install --no-cache-dir ".[dev]" fastapi uvicorn python-multipart jinja2

EXPOSE 8000

CMD ["uvicorn", "stm_web.app:app", "--host", "0.0.0.0", "--port", "8000"]
