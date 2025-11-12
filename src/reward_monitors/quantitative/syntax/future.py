from functools import lru_cache
from pylogics.parsers.ltl import parse_ltl

from pylogics.syntax.base import (
    And,
    Not,
    Or
)

from pylogics.syntax.ltl import (
    Atomic,
    PropositionalFalse,
    PropositionalTrue,
    FalseFormula,
    TrueFormula,
)

_ALLOWED_LEAVES = (
    Atomic,
    PropositionalTrue,
    PropositionalFalse,
    TrueFormula,
    FalseFormula,
    And,
    Or,
    Not
)

def _only_atoms_and_constants(node) -> bool:
    """
    Return True iff `node` is one of the allowed leaf kinds:
    Atomic, PropositionalTrue/False, TrueFormula, FalseFormula, And, Or, Not.
    Any other node type (involving temporal operators) -> False.
    """
    return isinstance(node, _ALLOWED_LEAVES)

@lru_cache(maxsize=128)
def is_future_formula_pylogics(formula) -> bool:
    """
    Return True iff `formula` contains temporal operators.
    """
    return not(_only_atoms_and_constants(formula))