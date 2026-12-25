FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt
COPY ml ./ml
COPY data ./data

CMD ["python", "-m", "ml.training.train"]