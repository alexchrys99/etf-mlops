# 1. Start with a lightweight Python 3.9 foundation
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy just the requirements first (for Docker caching)
COPY requirements.txt .

# 4. Install PyTorch explicitly for CPU to save space
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 5. Filter out the heavy GPU PyTorch from requirements, install the rest + web tools
RUN grep -i -v "torch" requirements.txt > req_no_torch.txt && \
    pip install --no-cache-dir -r req_no_torch.txt fastapi uvicorn pyarrow

# 6. Copy the rest of your project files (code, data, models) into the container
COPY . .

# 7. Open port 8000 to the outside world
EXPOSE 8000

# 8. The command to boot up the Hedge Fund API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
