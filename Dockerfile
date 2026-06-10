ARG CUDA_VERSION=13.3.0
ARG UBUNTU_VERSION=24.04

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION} AS build

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    libturbojpeg0-dev \
    ninja \
    pkg-config \
    tar \
    unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

ARG CMAKE_BUILD_TYPE=Release
RUN cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} \
    -DFACECTOR_USE_CUDA=ON \
    -DFACECTOR_ORT_CUDA_MAJOR=13 \
    -DFACECTOR_USE_COREML=OFF \
    && cmake --build build

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION} AS runtime

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libturbojpeg0 \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /src/build/facector /app/facector
COPY --from=build /src/build/models /app/models
COPY --from=build /src/build/_deps/onnxruntime/src/onnxruntime/lib/libonnxruntime*.so* /app/
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

ENV FACECTOR_HOST=0.0.0.0 \
    FACECTOR_PORT=8080 \
    FACECTOR_MODEL=/app/models/w600k_r50.onnx \
    FACECTOR_DETECTOR_MODEL=/app/models/det_10g.onnx \
    FACECTOR_RESTART_ON_CRASH=0 \
    FACECTOR_RESTART_DELAY_SECONDS=2 \
    LD_LIBRARY_PATH=/app

EXPOSE 8080

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["/app/facector"]
