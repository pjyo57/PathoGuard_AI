# Vision-to-Assessment Integration Contract

## Proposed Vision Output

The vision inference module should return:

{
    "case_id": "case_001",
    "model_version": "resnet18-v1",
    "probabilities": {
        "NC": 0.05,
        "G3": 0.10,
        "G4": 0.80,
        "G5": 0.05
    }
}

The values above are synthetic examples,
not actual experimental results.

## Requirements

- Probabilities must be finite and non-negative.
- Probabilities must sum to approximately 1
  for a mutually exclusive classification model.
- Class names must match the training configuration.
- Model version must accompany every prediction.
- Ground-truth labels must not enter inference.
- Grad-CAM may be returned as a separate image.

## Dataset Dependency

The four-class probability contract is provisional.
It must be confirmed after inspecting SICAPv2 labels.

## Ownership

Vision model: Arpit Malhotra.
Reliability, retrieval and reporting: Jyothirmai Padavala.
