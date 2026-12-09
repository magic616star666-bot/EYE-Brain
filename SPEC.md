# EYE Brain Binary (EYEB) v0.1

Status: experimental research format.

## Goals
- Mobile-first model container for Android/Linux.
- Deterministic parsing and integrity checks.
- Tensor directory with random-access offsets.
- Per-tensor quantization metadata so future mixed precision can be tested.
- Hindi, Hinglish and English tokenizer/profile metadata.
- Streaming/memory-mapped friendly layout.
- Import experiments from open model formats without pretending a container alone improves intelligence.

## Non-goals for v0.1
- Training a foundation model from scratch.
- Claiming better quality than GGUF/ONNX without benchmarks.
- Finalizing quantization kernels before measurement.

## Binary layout
All integers are little-endian.

| Offset | Field |
|---|---|
| 0 | Magic: ASCII EYEB |
| 4 | Major version: uint16 |
| 6 | Minor version: uint16 |
| 8 | Header JSON length: uint32 |
| 12 | Payload length: uint64 |
| 20 | SHA-256 of payload: 32 bytes |
| 52 | UTF-8 JSON manifest |
| 52+manifest | Tensor/payload bytes |

The JSON manifest is canonical JSON (UTF-8, sorted keys, compact separators). Future versions will add an aligned tensor directory and tokenizer blocks while keeping versioned parsing.

## Initial profiles
- EYE Nano: ~100 MB
- EYE Mini: ~250 MB
- EYE Core: ~500 MB target
- EYE Plus: 1-3 GB

## Validation
A valid v0.1 file must have correct magic/version, exact declared lengths, valid JSON manifest and matching payload SHA-256.
