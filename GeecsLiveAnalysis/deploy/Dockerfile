# The live analysis image: GeecsLiveAnalysis and the three packages it
# imports, at the versions its poetry.lock pins. Context = the repository
# root, filtered by Dockerfile.dockerignore:
#   docker build --platform linux/amd64 -f GeecsLiveAnalysis/deploy/Dockerfile \
#     --build-arg GEECS_BUILD_COMMIT=$(git rev-parse HEAD) -t geecs-live-analysis .
# amd64 only: epicscorelibs, p4p and softioc have no linux-aarch64 cp311
# wheels in the lock, and this base image has no compiler to build them.
FROM python:3.11-slim

# opencv-python (GEECS-Analysis) needs these two system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "poetry>=2,<3" \
    && useradd --create-home --uid 1000 analysis

# The path dependencies keep their relative layout; Poetry installs them
# from it, so the sources stay in the image.
COPY GEECS-Schemas /src/GEECS-Schemas
COPY GEECS-Data-Utils /src/GEECS-Data-Utils
COPY GEECS-Analysis /src/GEECS-Analysis
COPY GeecsLiveAnalysis /src/GeecsLiveAnalysis
WORKDIR /src/GeecsLiveAnalysis
RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-ansi \
    && pip uninstall -y poetry

# One frame at a time per instance, several instances per host: one
# compute thread each (GEECS-Analysis' engine.stream lists these variables).
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    OPENCV_FOR_THREADS_NUM=1
# The commit the image is built from, served in Core_RBV.
ARG GEECS_BUILD_COMMIT=""
ENV GEECS_BUILD_COMMIT=${GEECS_BUILD_COMMIT}

USER analysis
ENTRYPOINT ["geecs-live-analysis"]
CMD ["/config/instance.yaml"]
