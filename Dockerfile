FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# The dataset is not bundled (about 650 MB). Download it on first run:
#   python scripts/download_data.py
# Then evaluate:
#   python -m src.evaluate --data data/mvtec-ad

CMD ["python", "-m", "src.evaluate", "--data", "data/mvtec-ad"]
