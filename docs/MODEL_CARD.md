---
license: agpl-3.0
library_name: onnx
pipeline_tag: object-detection
tags:
  - onnxruntime
  - experimental
---
# Vehicle Plate Detector

Single-class YOLOv8n detector for vehicle registration plates. The output contains pixel-space xyxy boxes and confidence scores.

## Model details

- **Status** Experimental candidate for offline evaluation.
- **Runtime** ONNX Runtime CPU with one intra-op and one inter-op thread.
- **Input** Float32 NCHW, [1, 3, 320, 320]. Supply upright pixels. EXIF rotation is left to the caller.
- **Default export** `int8`. Use `--variant` to select an export.
- **Scope** Independent production accuracy and end-to-end latency remain unverified.

| Variant | Artifact | Bytes |
| --- | --- | ---: |
| int8 | models/vehicle-plate-detector-int8.onnx | 3,322,185 |
| fp32 | models/vehicle-plate-detector-fp32.onnx | 12,112,829 |

## Inference

Run from a complete repository checkout with Python 3.12.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
python infer.py input.jpg
```

## Training and evaluation

The VRP checkpoint was adapted for three epochs on 1,978 examples with screened labels. Static INT8 quantization followed fine-tuning.

VRP validation subset, 320 images, INT8 at score > 0.05 and IoU ≥ 0.50. 318 TP, 17 FP and 9 FN. This measures localization only.

The repository contains a training summary and inference artifacts. Training data and optimizer state remain outside the repository. Use independent labels before making automated decisions.

## Provenance

Based on [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics), distributed under GNU AGPL v3. The adapted weights and detector postprocessing derive from [Thai Plate Detector](https://github.com/imsobluu/thai-plate-detector). The base checkpoint used [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) by Augmented Startups, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Fine-tuning also used [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) by CMU, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with converted detection labels.

[GitHub project](https://github.com/imsobluu/vehicle-plate-detector)

## License

The code and model weights are licensed under the [GNU Affero General Public License v3.0](https://huggingface.co/imsobluu/vehicle-plate-detector/blob/main/LICENSE). Third-party materials retain their respective licenses.
