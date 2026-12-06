This is a work in progress ONNX conformance test suite.
New operator tests have to be added.
When doing so, consider:

- The ONNX specs are the source of truth. The reference implementation and onnxruntime may have bugs. If so, those test cases are added to the xfails-*.txt files. The test generation is NEVER adapted to bugs in implementations.
- Keep it simple. Write Pythonic code.
