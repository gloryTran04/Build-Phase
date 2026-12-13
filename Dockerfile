# Production image: React UI is built in stage 1 and served by FastAPI in stage 2.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/
COPY examples/ examples/
COPY --from=web /web/dist web/dist
# Optional: mount data/ and models/ at runtime to serve the full datasets and live detector.
RUN useradd --create-home app && mkdir -p outputs && chown -R app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT}"]
