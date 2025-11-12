from pylogics.parsers.ltl import parse_ltl
from functools import lru_cache

from pylogics.syntax.base import (
    And,
    Not,
    Or
)
from pylogics.syntax.ltl import (
    Always,
    Atomic,
    Eventually,
    Next,
    PropositionalFalse,
    PropositionalTrue,
    Release,
    Until,
    WeakNext,
    FalseFormula,
    TrueFormula
)

def _has_eventually_or_until(node) -> bool:
    """Depth-first search of the formula AST."""
    # Direct hit
    if isinstance(node, (Eventually, Until)):
        return True

    # Unary operator (e.g., Not, Next, WeakNext, G, F, …)
    # pylogics names the child `argument`
    child = getattr(node, "argument", None)
    if child is not None:
        return _has_eventually_or_until(child)

    # N-ary / binary operators (And, Or, U, R, …) expose `operands`
    children = getattr(node, "operands", None)
    if children is not None:
        return any(_has_eventually_or_until(c) for c in children)

    # Atom / constant: nothing to inspect
    return False

@lru_cache(maxsize=128)
def is_safety_formula_pylogics(formula) -> bool:
    """
    Return True iff `formula` is a safety property according to the
    simplified criterion: absence of F (Eventually) and U (Until).
    The result is cached for up to 128 distinct inputs.
    """
    return not _has_eventually_or_until(formula)