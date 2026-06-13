# Build stage
FROM docker.io/library/rust:1.87-bookworm AS builder
WORKDIR /usr/src/reverie-api

# Install protobuf compiler (needed by some dependencies) and pkg-config
RUN apt-get update && apt-get install -y protobuf-compiler pkg-config libssl-dev && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
# Create a dummy main.rs to cache dependencies
RUN mkdir src && echo 'fn main() {}' > src/main.rs
RUN cargo build --release && rm -rf src

COPY . .
# Touch main.rs to force rebuild of actual code
RUN touch src/main.rs
RUN cargo build --release

# Runtime stage
FROM docker.io/library/debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates libssl3 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/src/reverie-api/target/release/reverie-api /usr/local/bin/reverie-api

EXPOSE 8087
ENTRYPOINT ["reverie-api"]
