# The frame relay's image: GeecsFrameRelay at the versions its poetry.lock
# pins. Context = this package's folder (it has no intra-repo dependency), so
# a camera host can build it from the public repository at a commit:
#   docker build -t geecs-frame-relay:local -f deploy/Dockerfile \
#     "https://github.com/GEECS-BELLA/GEECS-Plugins.git#<commit>:GeecsFrameRelay"
# amd64 only, as GeecsLiveAnalysis: p4p's wheels.
FROM python:3.11-slim

COPY . /src/GeecsFrameRelay
WORKDIR /src/GeecsFrameRelay
RUN pip install --no-cache-dir "poetry>=2,<3" \
    && poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-ansi \
    && pip uninstall -y poetry \
    && useradd --create-home --uid 1000 relay

# One thread per process for numpy: the relay's CPU is capped by its
# container (rule 8), and its encoder slots are its concurrency.
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
USER relay
ENTRYPOINT ["geecs-frame-relay"]
CMD ["serve", "/config/relay.yaml"]
