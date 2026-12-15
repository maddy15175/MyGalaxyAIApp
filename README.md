# MyGalaxyAIApp

An Android starter app for running TensorFlow Lite models locally using CPU, the TensorFlow Lite GPU delegate, or Android NNAPI.

## Requirements
- JDK 17
- Android SDK 35
- Android 6.0 (API 23) or newer

## Add a model
Copy your model to `app/src/main/assets/model.tflite`.

The starter currently supports at least one input and output, using the first FLOAT32 input and output tensors with fixed dimensions. It sends zero-filled input as a basic smoke test. Implement model-specific preprocessing and output decoding for a real application.

## Backends
- **CPU:** baseline compatibility option.
- **GPU:** uses the TensorFlow Lite GPU delegate when the device and model support it.
- **NNAPI:** asks Android to select an available accelerator. It may use an NPU, DSP, GPU, or CPU depending on device drivers and supported operations.

Selecting NNAPI does not guarantee NPU use. GPU delegate is not NPU acceleration.

## Build
```bash
gradle --no-daemon assembleDebug
```
APK: `app/build/outputs/apk/debug/app-debug.apk`

GitHub Actions builds the debug APK on pushes and pull requests to main. No model is bundled in this repository. Check model licensing before redistribution.
