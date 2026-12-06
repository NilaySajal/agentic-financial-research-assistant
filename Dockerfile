FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/data/hf

WORKDIR /app

# CPU-only PyTorch keeps the image small; sentence-transformers pulls it in.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY eval ./eval

RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "finresearch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
