This is a work in progress ONNX conformance test suite.
New operator tests have to be added.
When doing so, consider:

- The ONNX specs are the source of truth. The reference implementation and onnxruntime may have bugs. If so, those test cases are added to the xfails-*.txt files. The test generation is NEVER adapted to bugs in implementations.
- Keep it simple. Write Pythonic code.

## Scope: test only what the spec specifies

This project tests only what is specified by the ONNX specs. Behavior the specs leave undefined -- over/underflow in particular -- is not tested unless the spec states it explicitly. Testing at the edge of a dtype's range is still relevant and should be done if feasible: generate inputs whose results remain within the dtype's range (e.g. bound element magnitudes according to the operation's aggregation so reductions cannot overflow), rather than avoiding dtype extremes altogether.

## Prior art

- The https://github.com/data-apis/array-api-tests project pursuits similar goals. You may look at it for inspirations.
