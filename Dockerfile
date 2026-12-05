FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/data/hf-cache

ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} app \
    && useradd --uid ${USER_UID} --gid ${USER_GID} --create-home app

WORKDIR /app

COPY requirements.txt .

RUN pip install -r requirements.txt

USER app

CMD ["python", "-c", "import enterprise_gpt; print('enterprise_gpt', enterprise_gpt.__version__)"]
