FROM python:3.11-slim

WORKDIR /app

# Add system deps for some python packages (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential gcc git && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . /app

# Install Python deps
RUN python -m pip install --upgrade pip
RUN pip install -r requirements.txt

# Expose web port
EXPOSE 8000

# Default command: serve the FastAPI app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
