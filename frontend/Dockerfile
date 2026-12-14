FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy frontend code
COPY frontend/app.py .
COPY frontend/ui ./ui

# Expose port
EXPOSE 7861

# Run Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=7861", "--server.address=0.0.0.0"]