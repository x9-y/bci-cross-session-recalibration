# FALCON H1 submission image for per-session output calibration.
# Build from this directory:
#   docker build -t falcon-h1-fewshot .
# Model weights and h1_output_calibration.pkl must be present in this folder
# before building. They are not included in the public repository.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# The decoder itself is CPU-only; install a CPU PyTorch wheel from the local
# build context to keep the submission image smaller and avoid a CUDA
# dependency / unreliable bulky downloads during image builds.
COPY torch-2.4.1+cpu-cp311-cp311-linux_x86_64.whl /tmp/
RUN python3 -m pip install --no-cache-dir /tmp/torch-2.4.1+cpu-cp311-cp311-linux_x86_64.whl
RUN python3 -m pip install --no-cache-dir falcon_challenge

# Official evaluator environment variables (do not change).
ENV PREDICTION_PATH "/submission/submission.csv"
ENV PREDICTION_PATH_LOCAL "/tmp/submission.pkl"
ENV GT_PATH "/tmp/ground_truth.pkl"
ENV EVAL_DATA_PATH "/dataset/evaluation_data"

# Submission settings.
ENV EVALUATION_LOC remote
ENV SPLIT h1
ARG PHASE=test
ENV PHASE ${PHASE}
ENV BATCH_SIZE 1

WORKDIR /workspace

ARG CALIBRATION_FILE=h1_output_calibration.pkl
COPY decode.py streaming_decoder.py model.pkl ${CALIBRATION_FILE} /workspace/
# The decoder always receives /workspace/h1_output_calibration.pkl. For a
# baseline (uncalibrated) image, pass an empty calibration pickle as
# CALIBRATION_FILE, e.g. --build-arg CALIBRATION_FILE=empty_calibration.pkl.
RUN if [ "${CALIBRATION_FILE}" != "h1_output_calibration.pkl" ]; then cp "/workspace/${CALIBRATION_FILE}" /workspace/h1_output_calibration.pkl; fi

CMD ["/bin/bash", "-c", \
    "python decode.py --evaluation $EVALUATION_LOC --model-path /workspace/model.pkl --calibration-path /workspace/h1_output_calibration.pkl --split $SPLIT --phase $PHASE --batch-size $BATCH_SIZE"]
