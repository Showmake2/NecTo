# Build from NecTo-main: docker build -f web/Dockerfile -t necto-local .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /opt/NecTo-main
COPY code ./code
COPY web ./web
RUN python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r code/requirements.txt -e ./code -e ./web
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz',timeout=8)"
ENTRYPOINT ["python", "web/NecTo_web.py", "--no-browser", "--host", "0.0.0.0"]
