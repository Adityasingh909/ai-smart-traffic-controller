FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY traffic_agent/ ./traffic_agent/
COPY static/ ./static/
COPY main.py .

ENV PYTHONUNBUFFERED=1
ENV PORT=8765
EXPOSE 8765

CMD ["python3", "-u", "main.py"]
