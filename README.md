# JTorch

## Build / Run / Install

JDK 25 and the checked-in Gradle 9.8.2 wrapper are required. There are no third-party runtime dependencies; JUnit is test-only.

```bash
./gradlew clean check demoCheck      # gradlew.bat on Windows
./gradlew parityFast                 # differential PyTorch fixtures, all operators
./gradlew :examples:vertical-slice:run
./gradlew demoPackage                # jpackage app image + packaged smoke test
```
