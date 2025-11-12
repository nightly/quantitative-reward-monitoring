from functools import lru_cache
from typing import Iterable, Union

from flloat.parser.ltlf import LTLfParser
from flloat.ltlf import (
    LTLfFormula,
    # boolean nodes we don't need to match on explicitly
    LTLfTrue, LTLfFalse, LTLfNot, LTLfAnd, LTLfOr,
    # temporal nodes to detect
    LTLfNext, LTLfWeakNext, LTLfAlways, LTLfEventually, LTLfUntil, LTLfRelease,
)

_parser = LTLfParser()

# Treat any node exposing these child shapes as composite
def _children(node: LTLfFormula) -> Iterable[LTLfFormula]:
    f = getattr(node, "f", None)  # unary
    if f is not None:
        yield f
    formulae = getattr(node, "formulae", None)  # n-ary
    if formulae:
        yield from formulae
    left = getattr(node, "left", None)          # binary
    right = getattr(node, "right", None)
    if left is not None and right is not None:
        yield left
        yield right

_TEMPORAL = (
    LTLfNext, LTLfWeakNext, LTLfAlways, LTLfEventually, LTLfUntil, LTLfRelease
)

def _has_temporal_ast(node: LTLfFormula) -> bool:
    """True iff any temporal operator (X, W, G, F, U, R) occurs in the AST."""
    if isinstance(node, _TEMPORAL):
        return True
    return any(_has_temporal_ast(c) for c in _children(node))

def _to_ast(formula_or_str: Union[str, LTLfFormula]) -> LTLfFormula:
    return _parser(formula_or_str) if isinstance(formula_or_str, str) else formula_or_str

@lru_cache(maxsize=128)
def is_future_formula_flloat(formula_or_str: Union[str, LTLfFormula]) -> bool:
    """Return True iff `formula_or_str` contains at least one temporal operator."""
    ast = _to_ast(formula_or_str)
    return _has_temporal_ast(ast)