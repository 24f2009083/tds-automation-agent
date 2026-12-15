FROM python:3.12-slim

RUN groupadd -g 10001 tds && useradd -u 10001 -g 10001 -m -s /bin/sh tds

WORKDIR /workspace
USER 10001:10001
