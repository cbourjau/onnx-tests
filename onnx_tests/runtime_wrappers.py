import ctypes
from typing import Protocol

import numpy as np
import onnx
from onnx.helper import tensor_dtype_to_np_dtype
from onnx.reference import ReferenceEvaluator


class RunFunction(Protocol):
    def __call__(self, model: onnx.ModelProto) -> dict[str, np.ndarray]: ...


def _ortvalue_to_numpy(ort_value) -> np.ndarray:
    """Convert an ``OrtValue`` into a NumPy array.

    onnxruntime can produce tensors whose dtype has no native NumPy equivalent
    (e.g. ``bfloat16`` or the float8 types). Its own ``.numpy()`` refuses those, so
    we reconstruct the array from raw memory and reinterpret it with the matching
    ``ml_dtypes`` dtype.
    """
    dtype = np.dtype(tensor_dtype_to_np_dtype(ort_value.element_type()))
    if dtype.type.__module__ != "ml_dtypes":
        return ort_value.numpy()

    shape = tuple(ort_value.shape())
    n_elements = int(np.prod(shape, dtype=np.int64))
    buffer = (ctypes.c_char * (n_elements * dtype.itemsize)).from_address(
        ort_value.data_ptr()
    )
    return np.frombuffer(bytes(buffer), dtype=dtype).reshape(shape)


def run_ort(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Execute the given model using onnxruntime.

    The model must not require any inputs. Instead, any values required for the
    computation are serialized as constants in the model itself.
    """
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # The default thread pool is expensive to set up per session and
    # oversubscribes cores when tests run in parallel (pytest-xdist).
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=opt)
    output_names = [meta.name for meta in sess.get_outputs()]

    # Use IO binding rather than ``sess.run`` so that we get hold of the raw
    # ``OrtValue`` objects. This lets us read back tensors whose dtype NumPy
    # does not support natively (bfloat16, float8, ...).
    binding = sess.io_binding()
    for name in output_names:
        binding.bind_output(name)
    sess.run_with_iobinding(binding)

    return {
        name: _ortvalue_to_numpy(ort_value)
        for name, ort_value in zip(output_names, binding.get_outputs())
    }


def run_reference(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Execute the given model using the reference implementation.

    The model must not require any inputs. Instead, any values required for the
    computation are serialized as constants in the model itself.
    """
    sess = ReferenceEvaluator(model)
    result_list = sess.run(None, {})
    if not isinstance(result_list, list):
        raise TypeError(
            f"expected reference results as 'list', got `{type(result_list)}`"
        )

    non_str_names = [type(el) for el in sess.output_names if not isinstance(el, str)]
    if non_str_names:
        raise TypeError(
            f"expected output names to be of type 'str', got `{non_str_names}`"
        )
    return {k: v for k, v in zip(sess.output_names, result_list)}  # type: ignore
