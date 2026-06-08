# facector

CMake-based C++ HTTP service for InsightFace face embeddings.

The build downloads:

- ONNX Runtime C++ binary release
- libjpeg-turbo
- cpp-httplib
- the default InsightFace `buffalo_l` recognition model, `w600k_r50.onnx`
- the default InsightFace `buffalo_l` SCRFD detector model, `det_10g.onnx`

The service exposes:

- `GET /health`
- `POST /embed` with a raw JPEG body and `Content-Type: image/jpeg`

`POST /embed` decodes the JPEG, detects the best face with SCRFD, aligns it with the ArcFace 5-point template, normalizes RGB pixels to `[-1, 1]`, runs the recognition model, and returns the raw embedding as a JSON array.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

On Linux x64, the default build downloads ONNX Runtime's GPU package and appends the CUDA execution provider before creating the session. ONNX Runtime keeps CPU as the fallback provider. To force CPU-only on Linux x64:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFACECTOR_USE_CUDA=OFF
cmake --build build
```

On macOS there is no ONNX Runtime Metal execution provider in the downloaded C++ package. The default build appends the CoreML execution provider instead, which can use Apple's acceleration stack for supported subgraphs and falls back to CPU for the rest. To force CPU-only on macOS:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFACECTOR_USE_COREML=OFF
cmake --build build
```

## Run

```sh
./build/facector
```

Optional environment variables:

- `FACECTOR_MODEL`: path to an ONNX model
- `FACECTOR_DETECTOR_MODEL`: path to an SCRFD detector ONNX model with 5-point landmark outputs
- `FACECTOR_HOST`: bind host, default `0.0.0.0`
- `FACECTOR_PORT`: bind port, default `8080`

Example request:

```sh
curl -sS \
  -H 'Content-Type: image/jpeg' \
  --data-binary @face.jpg \
  http://127.0.0.1:8080/embed
```

## Notes

If multiple faces are present, the service embeds the face with the best area-plus-center score after NMS.
