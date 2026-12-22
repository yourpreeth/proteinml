# Works on Render, Fly.io, Hugging Face Spaces (Docker), Google Cloud Run, Azure, ...
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8501 AUTH_DB_PATH=/data/users.db
RUN mkdir -p /data
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
