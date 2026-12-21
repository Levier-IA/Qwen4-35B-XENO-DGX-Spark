# SPDX-License-Identifier: Apache-2.0
# Self-contained multi-stage production Dockerfile for TensorFold (Qwen4-35B-A3B XENO + Sidecar).
# Builds from source: libjpeg-turbo, libwebp, tensorfold-native, libtfgrammar.so, and libxeno_xnt_cuda.so.

FROM nvidia/cuda:13.0.2-devel-ubuntu24.04 AS build
ARG ZIG_VERSION=0.17.0
ARG CUDA_SM=121
ARG LIBJPEG_TURBO_VERSION=3.1.4.1
ARG LIBJPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG LIBWEBP_VERSION=1.6.0
ARG LIBWEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
ARG TARGETARCH

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils git build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      amd64) zarch=x86_64 ;; \
      arm64) zarch=aarch64 ;; \
      *) echo "unsupported arch: ${TARGETARCH:-unknown}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${zarch}-linux-${ZIG_VERSION}.tar.xz"; \
    mkdir -p /opt/zig; \
    tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1; \
    rm /tmp/zig.tar.xz; \
    /opt/zig/zig version

# Build pinned vision decoder libraries (libjpeg-turbo 3.1.4.1 & libwebp 1.6.0) required by --vision.
RUN set -eux; \
    mkdir -p /tmp/vision-src /opt/vision-libs; \
    curl -fsSL -o /tmp/vision-src/libjpeg-turbo.tar.gz \
      "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz"; \
    echo "${LIBJPEG_TURBO_SHA256}  /tmp/vision-src/libjpeg-turbo.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/vision-src/libjpeg-turbo.tar.gz -C /tmp/vision-src; \
    cmake -S "/tmp/vision-src/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}" -B /tmp/vision-src/jpeg-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON; \
    cmake --build /tmp/vision-src/jpeg-build --target install; \
    curl -fsSL -o /tmp/vision-src/libwebp.tar.gz \
      "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${LIBWEBP_VERSION}.tar.gz"; \
    echo "${LIBWEBP_SHA256}  /tmp/vision-src/libwebp.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/vision-src/libwebp.tar.gz -C /tmp/vision-src; \
    cmake -S "/tmp/vision-src/libwebp-${LIBWEBP_VERSION}" -B /tmp/vision-src/webp-build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF \
      -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF; \
    cmake --build /tmp/vision-src/webp-build --target install; \
    rm -rf /tmp/vision-src

WORKDIR /tensorfold
COPY . /tensorfold

# Build TensorFold native binary with CUDA sm_${CUDA_SM} kernels (BF16 + XNT1 + Sidecar).
RUN /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${CUDA_SM}" -Doptimize=fast --prefix /opt/tensorfold native

# Build fused Blackwell CUDA XNT1 decoder + 128x128 E4M3 FP8G quantizer/packer (exact IEEE-754: no --use_fast_math).
RUN mkdir -p /opt/tensorfold/native/lib && \
    /usr/local/cuda/bin/nvcc -O3 -arch="sm_${CUDA_SM}" --shared -Xcompiler -fPIC \
      -o /opt/tensorfold/native/lib/libxeno_xnt_cuda.so \
      zig/kernels/cuda/xeno_xnt_experts_cuda.cu && \
    test -s /opt/tensorfold/native/lib/libxeno_xnt_cuda.so

# Build libtfgrammar.so (structured output / required tool calls) from the pinned xgrammar release.
RUN set -eux; \
    git clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /opt/xgrammar; \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "97787376faee5ed8466cfad57c99855e4ce2f6aa"; \
    /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast \
      --prefix /opt/tensorfold -j"$(nproc)"; \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so; \
    rm -rf /opt/xgrammar

FROM nvidia/cuda:13.0.2-base-ubuntu24.04 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libcublas-13-0 libnccl2 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o ubuntu -g ubuntu /huggingface

COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=build /opt/vision-libs /opt/vision-libs

ENV PATH=/opt/tensorfold/native/bin:$PATH \
    LD_LIBRARY_PATH=/opt/tensorfold/native/lib:/opt/vision-libs/lib:${LD_LIBRARY_PATH:-} \
    HF_HOME=/huggingface \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    TENSORFOLD_LIBTURBOJPEG=/opt/vision-libs/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/vision-libs/lib/libwebpdecoder.so.3

USER ubuntu
EXPOSE 8080
ENTRYPOINT ["tensorfold-native"]
CMD ["--version"]
