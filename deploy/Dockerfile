ARG BASE=python:3.12-slim
FROM ${BASE}
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
