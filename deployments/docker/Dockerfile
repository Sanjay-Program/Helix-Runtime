# Multi-stage, minimal, non-root Helix Server image (never bundles model weights).
FROM fedora:43 AS builder
RUN dnf install -y gcc cmake make pcre2-devel && dnf clean all
WORKDIR /src
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY server ./server
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release \
      -DBDNA_BUILD_TESTS=OFF -DBDNA_BUILD_BENCHMARKS=OFF -DBDNA_BUILD_EXAMPLES=OFF && \
    cmake --build /build -j2 --target helix helix-server

FROM fedora:43 AS runtime
RUN dnf install -y pcre2 curl-minimal && dnf clean all && \
    useradd --system --uid 10001 --no-create-home --shell /sbin/nologin helix
COPY --from=builder /build/helix /usr/local/bin/helix
COPY --from=builder /build/helix-server /usr/local/bin/helix-server
USER 10001:10001
VOLUME ["/models"]
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/ready || exit 1
ENTRYPOINT ["/usr/local/bin/helix-server"]
CMD ["--host", "0.0.0.0", "--port", "8080", "--model", "/models/model.gguf", "--threads", "4"]
