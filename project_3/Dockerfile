FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_DIR=/app/models \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py energy.py registry.py ./
COPY .streamlit ./.streamlit
COPY data/appliances.csv ./data/appliances.csv
RUN useradd --uid 10001 --no-create-home energolab \
    && mkdir /app/models \
    && chown energolab:energolab /app/models
USER energolab
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
