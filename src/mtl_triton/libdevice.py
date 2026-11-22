"""libdevice for Metal.

`triton.language.extra.libdevice` resolves to this module when kernels are
compiled for Metal (`MetalBackend.get_module_map`). Each function is an
`extern_elementwise` call to `__mtl_<function>_<dtype>`; mtl_triton._C maps
every such symbol to Metal Shading Language: a Metal standard-library call,
an expression, or a function of mtl-triton's MSL math prelude.

Floating-point functions take fp32, fp16 and bf16 (fp16 and bf16 are computed
in fp32 and rounded once). Functions with no meaning on Metal are not defined,
so using one fails to compile with an AttributeError naming it: rounding-mode
variants other than round-to-nearest (`*_rz`, `*_rd`, `*_ru`) of arithmetic,
which Metal cannot select; anything on fp64, which Apple GPUs lack;
`byte_perm` and `rcp64h`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from triton.language import core

_FLOATS = ("fp32", "fp16", "bf16")
_SUFFIX = {
    "fp32": "f32",
    "fp16": "f16",
    "bf16": "bf16",
    "int32": "i32",
    "int64": "i64",
    "uint32": "u32",
    "uint64": "u64",
}

# Every function this module defines, with its signatures: argument dtypes and
# result dtype. The MSL for each symbol is in csrc/MSLPrinter.cpp.
_Sig = tuple[tuple[str, ...], str]


def _unary(*dtypes: str) -> list[_Sig]:
    return [((d,), d) for d in dtypes]


def _binary(*dtypes: str) -> list[_Sig]:
    return [((d, d), d) for d in dtypes]


def _ternary(*dtypes: str) -> list[_Sig]:
    return [((d, d, d), d) for d in dtypes]


def _to(src: Sequence[str], dst: str) -> list[_Sig]:
    return [((d,), dst) for d in src]


_SIGNATURES: dict[str, list[_Sig]] = {
    # Integers
    "clz": _to(("int32", "int64"), "int32"),
    "popc": _to(("int32", "int64"), "int32"),
    "ffs": _to(("int32", "int64"), "int32"),
    "brev": _unary("int32", "int64"),
    "mulhi": _binary("int32", "uint32", "int64", "uint64"),
    "mul24": _binary("int32", "uint32"),
    "hadd": _binary("int32", "uint32"),
    "rhadd": _binary("int32", "uint32"),
    "sad": [(("int32", "int32", "uint32"), "int32"), (("uint32", "uint32", "uint32"), "uint32")],
    "abs": _unary("int32", "int64", *_FLOATS),
    # Rounding and classification
    "floor": _unary(*_FLOATS),
    "ceil": _unary(*_FLOATS),
    "trunc": _unary(*_FLOATS),
    "round": _unary(*_FLOATS),
    "rint": _unary(*_FLOATS),
    "nearbyint": _unary(*_FLOATS),
    "llrint": _to(_FLOATS, "int64"),
    "llround": _to(_FLOATS, "int64"),
    "isnan": _to(_FLOATS, "int32"),
    "isinf": _to(_FLOATS, "int32"),
    "finitef": _to(_FLOATS, "int32"),
    "signbit": _to(_FLOATS, "int32"),
    "ilogb": _to(_FLOATS, "int32"),
    "logb": _unary(*_FLOATS),
    "saturatef": _unary(*_FLOATS),
    "copysign": _binary(*_FLOATS),
    "nextafter": _binary(*_FLOATS),
    "fdim": _binary(*_FLOATS),
    "fmod": _binary(*_FLOATS),
    "remainder": _binary(*_FLOATS),
    "ldexp": [((d, "int32"), d) for d in _FLOATS],
    "scalbn": [((d, "int32"), d) for d in _FLOATS],
    # Round-to-nearest arithmetic: Metal's own rounding.
    "add_rn": _binary(*_FLOATS),
    "sub_rn": _binary(*_FLOATS),
    "mul_rn": _binary(*_FLOATS),
    "div_rn": _binary(*_FLOATS),
    "rcp_rn": _unary(*_FLOATS),
    "sqrt_rn": _unary(*_FLOATS),
    "rsqrt_rn": _unary(*_FLOATS),
    "fma_rn": _ternary(*_FLOATS),
    "fma": _ternary(*_FLOATS),
    "fast_dividef": _binary("fp32"),
    # Conversions; float-to-integer conversions have all four rounding modes.
    **{
        f"float2{to}_{mode}": _to(("fp32",), dtype)
        for to, dtype in (("int", "int32"), ("uint", "int32"), ("ll", "int64"), ("ull", "int64"))
        for mode in ("rn", "rz", "rd", "ru")
    },
    "int2float_rn": _to(("int32",), "fp32"),
    "uint2float_rn": _to(("uint32",), "fp32"),
    "ll2float_rn": _to(("int64",), "fp32"),
    "ull2float_rn": _to(("uint64",), "fp32"),
    "int_as_float": _to(("int32",), "fp32"),
    "uint_as_float": _to(("uint32",), "fp32"),
    "float_as_int": _to(("fp32",), "int32"),
    "float_as_uint": _to(("fp32",), "int32"),
    # Exponentials, logarithms, powers
    "sqrt": _unary(*_FLOATS),
    "rsqrt": _unary(*_FLOATS),
    "cbrt": _unary(*_FLOATS),
    "rcbrt": _unary(*_FLOATS),
    "exp": _unary(*_FLOATS),
    "exp2": _unary(*_FLOATS),
    "exp10": _unary(*_FLOATS),
    "expm1": _unary(*_FLOATS),
    "log": _unary(*_FLOATS),
    "log2": _unary(*_FLOATS),
    "log10": _unary(*_FLOATS),
    "log1p": _unary(*_FLOATS),
    "pow": [*_binary(*_FLOATS), *[((d, "int32"), d) for d in _FLOATS]],
    "hypot": _binary(*_FLOATS),
    "rhypot": _binary(*_FLOATS),
    "norm3d": _ternary(*_FLOATS),
    "rnorm3d": _ternary(*_FLOATS),
    "norm4d": [((d, d, d, d), d) for d in _FLOATS],
    "rnorm4d": [((d, d, d, d), d) for d in _FLOATS],
    # Trigonometric and hyperbolic
    **{
        fn: _unary(*_FLOATS)
        for fn in (
            "sin",
            "cos",
            "tan",
            "sinpi",
            "cospi",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
        )
    },
    "atan2": _binary(*_FLOATS),
    # Fast (Metal fast-math) variants
    **{
        f"fast_{fn}f": _unary("fp32")
        for fn in ("sin", "cos", "tan", "exp", "exp10", "log", "log2", "log10", "tanh")
    },
    "fast_powf": _binary("fp32"),
    # Special functions (MSL math prelude)
    **{
        fn: _unary(*_FLOATS)
        for fn in (
            "erf",
            "erfc",
            "erfcx",
            "erfinv",
            "erfcinv",
            "normcdf",
            "normcdfinv",
            "lgamma",
            "tgamma",
            "j0",
            "j1",
            "y0",
            "y1",
            "cyl_bessel_i0",
            "cyl_bessel_i1",
        )
    },
    "jn": [(("int32", d), d) for d in _FLOATS],
    "yn": [(("int32", d), d) for d in _FLOATS],
}


def _define(name: str, signatures: list[_Sig]) -> Callable[..., Any]:
    table = {
        tuple(core.dtype(a) for a in args): (
            f"__mtl_{name}_{'_'.join(_SUFFIX[a] for a in args)}",
            core.dtype(ret),
        )
        for args, ret in signatures
    }

    def fn(*args: Any, _semantic: Any = None) -> Any:
        return core.extern_elementwise("", "", list(args), table, is_pure=True, _semantic=_semantic)

    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = f"libdevice `{name}` for Metal."
    return core.extern(fn)  # type: ignore[no-any-return]


for _name, _sigs in _SIGNATURES.items():
    globals()[_name] = _define(_name, _sigs)

__all__ = sorted(_SIGNATURES)
