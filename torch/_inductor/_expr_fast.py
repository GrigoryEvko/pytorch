# mypy: allow-untyped-defs
"""
Fast-path expression utilities that bypass SymPy for concrete/trivial cases.

SymPy operations like expand() and xreplace() cost 2-50us per call.
With static shapes (the default torch.compile mode), 80-95% of expressions
are concrete integers where that overhead is pure waste.  The functions here
provide drop-in replacements that short-circuit the common cases.
"""

from typing import Optional

import sympy

from torch.utils._sympy.functions import (
    CeilDiv,
    FloorDiv,  # CleanDiv is a subclass of FloorDiv, so isinstance(x, FloorDiv) covers both
    Identity,
    ModularIndexing,
)


# ---------------------------------------------------------------------------
# try_evaluate_int
# ---------------------------------------------------------------------------

def try_evaluate_int(expr) -> Optional[int]:
    """Try to reduce *expr* to a Python int.  Returns None if symbolic."""
    if isinstance(expr, int):
        return expr
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Add):
        total = 0
        for a in expr.args:
            v = try_evaluate_int(a)
            if v is None:
                return None
            total += v
        return total
    if isinstance(expr, sympy.Mul):
        product = 1
        for a in expr.args:
            v = try_evaluate_int(a)
            if v is None:
                return None
            product *= v
        return product
    # CleanDiv is a subclass of FloorDiv, so this catches both
    if isinstance(expr, FloorDiv):
        a = try_evaluate_int(expr.args[0])
        b = try_evaluate_int(expr.args[1])
        if a is not None and b is not None and b != 0:
            return a // b
        return None
    if isinstance(expr, ModularIndexing):
        base = try_evaluate_int(expr.args[0])
        divisor = try_evaluate_int(expr.args[1])
        modulus = try_evaluate_int(expr.args[2])
        if base is not None and divisor is not None and modulus is not None:
            if divisor != 0 and modulus != 0:
                return (base // divisor) % modulus
        return None
    # CeilDiv.__new__ rewrites to FloorDiv/CleanDiv, so CeilDiv instances
    # should not appear in practice.  Handle defensively anyway.
    if isinstance(expr, CeilDiv):
        a = try_evaluate_int(expr.args[0])
        b = try_evaluate_int(expr.args[1])
        if a is not None and b is not None and b != 0:
            return -(-a // b)
        return None
    # Identity wraps an expression to prevent expansion.  Do NOT unwrap it
    # here — the caller (fast_expand) is responsible for deciding whether to
    # preserve or strip the Identity wrapper.  Returning a concrete int would
    # cause fast_expand to emit a bare Integer, silently discarding the
    # Identity semantics.
    #
    # Symbol, Identity, or anything else we can't evaluate
    return None


# ---------------------------------------------------------------------------
# fast_expand
# ---------------------------------------------------------------------------

def fast_expand(expr):
    """Drop-in replacement for ``sympy.expand(expr)``."""
    if isinstance(expr, int):
        return sympy.Integer(expr)
    if isinstance(expr, sympy.Integer):
        return expr
    if isinstance(expr, sympy.Symbol):
        return expr
    v = try_evaluate_int(expr)
    if v is not None:
        return sympy.Integer(v)
    # Identity deliberately prevents expansion (e.g. to preserve int bitwidth
    # in generated code — see lowering.py).  sympy.expand() preserves the
    # Identity wrapper, so we must do the same: expand the inner expression
    # but re-wrap it.
    if isinstance(expr, Identity):
        return Identity(fast_expand(expr.args[0]))
    return sympy.expand(expr)


# ---------------------------------------------------------------------------
# fast_xreplace
# ---------------------------------------------------------------------------

def fast_xreplace(expr, replacements):
    """Optimised ``sympy.expand(expr).xreplace(replacements)``."""
    if isinstance(expr, (int, sympy.Integer)):
        return expr
    if isinstance(expr, sympy.Symbol):
        return replacements.get(expr, expr)
    if not expr.free_symbols & replacements.keys():
        return expr
    return fast_expand(expr).xreplace(replacements)


# ---------------------------------------------------------------------------
# fast_free_symbols_intersect
# ---------------------------------------------------------------------------

def fast_free_symbols_intersect(expr, symbol_set) -> bool:
    """Does *expr* reference any symbol in *symbol_set*?"""
    if isinstance(expr, (int, sympy.Integer, float)):
        return False
    if isinstance(expr, sympy.Symbol):
        return expr in symbol_set
    return bool(expr.free_symbols & symbol_set)
