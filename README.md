# JTorch

JTorch is a PyTorch-style tensor, autograd and neural-network library in pure Java (JDK 25). It targets exact PyTorch semantics for shapes, strides, views and gradients, with a dependency-free CPU reference backend and optional native/GPU backends planned through the Foreign Function & Memory API instead of JNI.

## Screenshots

The TensorLab training workbench after five epochs on the synthetic digit classifier:

![TensorLab training workbench](assets/screenshots/tensorlab-training-loss.png)

Vision Inspector classifying an image with the compact fixture model:

![Vision Inspector](assets/screenshots/vision-inspector.png)

## Features

- Dense strided CPU and meta tensors for `float32`, `float64`, `int32`, `int64`, `bool`, and `complex64`/`complex128` (FFT), with shared-storage views and exact `int64` arithmetic.
- Priority-ordered dispatcher with schema-validated arguments, per-key registration and composite decompositions.
- Reverse-mode autograd with gradient accumulation, broadcast reduction, saved-tensor version checks, tensor hooks and `retainGraph`.
- 107 schema-declared PyTorch-compatible operators, each checked against pinned PyTorch 2.11.0 fixtures for values, shapes, strides, dtypes, gradients and meta/CPU agreement.
- Neural-network modules (Linear, Conv2d, pooling, normalization, attention, transformer layers and more), losses, SGD/Adam/AdamW optimizers and learning-rate schedulers.
- Tensor datasets, samplers, deterministic batching and bounded virtual-thread prefetch.
- Checksummed native checkpoints and Safetensors I/O (never pickle), plus ONNX import foundations.
- TensorLab training workbench and Vision Inspector demos, both with headless smoke tests.

## Requirements

- JDK 25
- The checked-in Gradle 9.8.2 wrapper (no separate Gradle install)

There are no third-party runtime dependencies; JUnit is test-only.

## Build

```bash
./gradlew clean check demoCheck      # gradlew.bat on Windows
./gradlew parityFast                 # differential PyTorch fixtures, all operators
./gradlew demoPackage                # jpackage app image + packaged smoke test
```

The PyTorch oracle is optional: the generated fixtures are checked in, so the build never needs Python. To regenerate them:

```bash
python3 tools/oracle/generate.py
python3 tools/oracle/optimizers.py
python3 tools/oracle/safetensors_fixture.py
python3 tools/oracle/vision_fixture.py
```

## Run

```bash
./gradlew :examples:vertical-slice:run
./gradlew :demos:vision-inspector:demoCheck
./gradlew :demos:tensorlab:mnistCheck -PmnistDir=/path/to/mnist-idx
```

## Usage

```java
Tensor x = Torch.tensor(new float[] {1, 2, 3, 4}, Shape.of(2, 2)).requiresGrad(true);
Tensor w = Torch.randn(Shape.of(2, 1), TensorOptions.defaults().requiresGrad(true));
Tensor loss = x.matmul(w).square().mean();
loss.backward();
SGD.builder().parameters(List.of(new Parameter(w))).learningRate(1e-2).build().step();
```

This slice is executable in [`examples/vertical-slice`](examples/vertical-slice), and its values and gradients are checked against PyTorch fixtures.

Design, architecture and milestones are documented in [docs/DESIGN.md](docs/DESIGN.md); contributor instructions are in [AGENTS.md](AGENTS.md).
