FROM python:3.11-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-serve.txt
COPY pyproject.toml params.yaml ./
COPY src ./src
COPY backend ./backend
COPY knowledge ./knowledge
RUN pip install --no-cache-dir -e .
# The trained checkpoint is mounted at runtime: ./checkpoints -> /app/checkpoints
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
