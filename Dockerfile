FROM python:3.11-slim

WORKDIR /MalDataGen

RUN apt-get update && apt-get install -y --no-install-recommends \
    unzip \
    dos2unix \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt /MalDataGen/requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

COPY ./ /MalDataGen/

CMD ["/bin/bash", "/MalDataGen/Scripts/app_run.sh"]
