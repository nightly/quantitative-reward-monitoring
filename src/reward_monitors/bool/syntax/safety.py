from functools import lru_cache
from typing import Iterable, Union

from flloat.parser.ltlf import LTLfParser
from flloat.ltlf import (
    LTLfFormula,
    LTLfEventually, LTLfUntil,  # the only two we “match” on
)

_parser = LTLfParser()

def _children(node: LTLfFormula) -> Iterable[LTLfFormula]:
    """Yield child nodes for flloat's common shapes (unary, binary, n-ary)."""
    # unary: .f
    f = getattr(node, "f", None)
    if f is not None:
        yield f
    # n-ary: .formulae
    formulae = getattr(node, "formulae", None)
    if formulae:
        yield from formulae
    # binary: .left / .right
    left = getattr(node, "left", None)
    right = getattr(node, "right", None)
    if left is not None and right is not None:
        yield left
        yield right

def _has_eventually_or_until_ast(node: LTLfFormula) -> bool:
    """Depth-first search: True iff there is any F (Eventually) or U (Until)."""
    if isinstance(node, (LTLfEventually, LTLfUntil)):
        return True
    return any(_has_eventually_or_until_ast(c) for c in _children(node))

def _to_ast(formula_or_str: Union[str, LTLfFormula]) -> LTLfFormula:
    return _parser(formula_or_str) if isinstance(formula_or_str, str) else formula_or_str

@lru_cache(maxsize=128)
def _is_safety_by_canon(canonical: str) -> bool:
    return not _has_eventually_or_until_ast(_parser(canonical))

def is_safety_formula_flloat(formula_or_str: Union[str, LTLfFormula]) -> bool:
    """
    Simplified safety test: True iff the formula contains **no** F (Eventually) and **no** U (Until).
    Accepts an LTLf string or a parsed flloat AST node. Results cached by canonical string.
    """
    ast = _to_ast(formula_or_str)
    return _is_safety_by_canon(str(ast))
