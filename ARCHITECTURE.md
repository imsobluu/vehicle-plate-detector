# Vehicle Plate Detector architecture

```mermaid
flowchart LR
  A[Image] --> B[Preprocessing] --> C[ONNX Runtime] --> D[Postprocessing]
  E[SHA256SUMS] --> F[Verified weights] --> C
```

```mermaid
flowchart TD
  T[Tests] --> I[infer.py]
  I --> J[config.json]
  I --> M[models]
```

Single-class YOLOv8n detector for vehicle registration plates. The output contains pixel-space xyxy boxes and confidence scores.

The CLI reads local files only. Check the manifest against a trusted revision before execution. The model stays in memory for the session. Training summaries and evaluation reports are outside the inference path.
