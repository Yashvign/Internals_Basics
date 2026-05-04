FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY models/ models/
COPY src/ src/
COPY results/ results/

ENTRYPOINT ["python", "src/predict_cli.py"]

