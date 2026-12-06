import math
from collections.abc import Callable
from types import ModuleType
from typing import Any

import ml_dtypes
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hyn

from onnx_tests import helpers as h
from onnx_tests._base_draw import TestCaseDraw


@st.composite
def cumsum(
    draw: st.DrawFn, dtype: np.dtype, dtype_axis: np.dtype, op: ModuleType
) -> TestCaseDraw:
    x = draw(h.arrays(dtype, shape=hyn.array_shapes(min_dims=1, min_side=0)))
    rank = x.ndim

    axis = np.asarray(draw(st.integers(-rank, rank - 1)), dtype_axis)
    return TestCaseDraw(
        inputs={"x": x, "axis": axis},
        attribute_kwargs={
            "exclusive": draw(st.booleans().map(int)),
            "reverse": draw(st.booleans().map(int)),
        },
        spox_fun=op.cumsum,
    )


@st.composite
def reduce_l1(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_l1))


@st.composite
def reduce_l2(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_l2))


@st.composite
def reduce_log_sum(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_log_sum))


@st.composite
def reduce_log_sum_exp(
    draw: st.DrawFn, dtype: np.dtype, op: ModuleType
) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_log_sum_exp))


@st.composite
def reduce_max(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_max))


@st.composite
def reduce_mean(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_mean))


@st.composite
def reduce_min(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_min))


@st.composite
def reduce_prod(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_prod))


@st.composite
def reduce_sum(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_sum))


@st.composite
def reduce_sum_square(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_reduce(dtype, op.reduce_sum_square))


def _safe_bound(dtype: np.dtype, op_name: str, group_size: int) -> int | float | None:
    """Largest element magnitude such that the reduction cannot overflow.

    Overflow behavior of integer reductions is unspecified in the ONNX spec and
    implementations disagree (some saturate, some wrap); bounding the inputs keeps the
    generated test cases within the defined regime. ``group_size`` is the number of
    elements each output element aggregates.
    """
    if op_name in {"reduce_sum", "reduce_l1", "reduce_mean"}:
        if dtype.kind in "iu":
            return int(np.iinfo(dtype).max) // group_size
        return None
    if op_name in {"reduce_l2", "reduce_sum_square"}:
        # sum of squares of ``group_size`` elements must stay in range
        if dtype.kind in "iu":
            return math.isqrt(int(np.iinfo(dtype).max) // group_size)
        if h._is_float_dtype(dtype):
            info = ml_dtypes.finfo(dtype) if h._is_ml_dtype(dtype) else np.finfo(dtype)
            # hypothesis requires bounds exactly representable in the target
            # dtype, so cast into it; the margin exceeds half an ulp such that
            # rounding cannot push the sum of squares above the dtype maximum
            eps = float(info.eps)
            raw = math.sqrt(info.max / group_size) * (1 - 4 * eps)
            return float(dtype.type(raw))
        return None
    if op_name == "reduce_prod":
        if dtype.kind in "iu":
            return h._int_root(int(np.iinfo(dtype).max), group_size)
        return None
    return None


@st.composite
def _reduce(draw: st.DrawFn, dtype: np.dtype, spox_fun: Callable) -> TestCaseDraw:
    # TODO: onnxruntime fails badly for 0-rank and 0-sized inputs
    # array = data.draw(h.arrays(dtype, shape=hyn.array_shapes(min_dims=0, min_side=0)))

    shape = draw(hyn.array_shapes(min_dims=1, min_side=1))
    axes = []
    for axis in range(len(shape)):
        maybe_axis = draw(st.sampled_from([None, axis, axis - len(shape)]))
        if maybe_axis is not None:
            axes.append(maybe_axis)

    rand = draw(st.randoms())
    rand.shuffle(axes)

    # Number of elements aggregated into each output element. Without axes the
    # reduction may cover the whole array (noop_with_empty_axes=0), so be
    # conservative in that case.
    reduced_dims = {axis % len(shape) for axis in axes}
    group_size = (
        math.prod(shape[d] for d in reduced_dims) if reduced_dims else math.prod(shape)
    )

    bound = _safe_bound(dtype, spox_fun.__name__, group_size)
    value_kwargs: dict[str, Any] = {}
    if bound is not None:
        # unsigned dtypes cannot represent negative bounds
        lower = 0 if dtype.kind == "u" else -bound
        value_kwargs = {"min_value": lower, "max_value": bound}
    data = draw(h.arrays(dtype, shape=shape, **value_kwargs))

    return TestCaseDraw(
        inputs={
            "data": data,
            "axes": axes if axes is None else np.asarray(axes, dtype=np.int64),
        },
        attribute_kwargs={
            "keepdims": draw(st.sampled_from([0, 1])),
            "noop_with_empty_axes": draw(st.sampled_from([0, 1])),
        },
        spox_fun=spox_fun,
    )


@st.composite
def max(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_variadic_reduce(dtype, op.max))


@st.composite
def min(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_variadic_reduce(dtype, op.min))


@st.composite
def mean(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_variadic_reduce(dtype, op.mean))


@st.composite
def sum(draw: st.DrawFn, dtype: np.dtype, op: ModuleType) -> TestCaseDraw:
    return draw(_variadic_reduce(dtype, op.sum))


@st.composite
def _variadic_reduce(
    draw: st.DrawFn, dtype: np.dtype, spox_fun: Callable
) -> TestCaseDraw:
    num_shapes = draw(st.integers(1, 5))
    shapes = draw(
        hyn.mutually_broadcastable_shapes(num_shapes=num_shapes, min_side=0, min_dims=0)
    )
    arrays = [draw(h.arrays(dtype, shape=s)) for s in shapes.input_shapes]

    return TestCaseDraw(
        inputs={"data_0": arrays},
        attribute_kwargs={},
        spox_fun=spox_fun,
    )
