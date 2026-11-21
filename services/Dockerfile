FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

FROM base AS smoke
RUN pip install --no-cache-dir numpy==2.2.6
COPY scripts/smoke.py scripts/check_configurations.py scripts/
ENTRYPOINT ["python", "scripts/smoke.py"]

FROM base AS server
ARG SERVICE
COPY requirements/serving.txt requirements/serving.txt
COPY requirements/${SERVICE}.txt requirements/server.txt
RUN pip install --no-cache-dir -r requirements/server.txt
COPY common/ort_model.py common/ort_model.py
COPY services/${SERVICE}/ services/${SERVICE}/
