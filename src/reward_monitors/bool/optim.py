from typing import Optional, Set
from pythomata import PropositionalInterpretation
import sympy
from sympy.logic.boolalg import BooleanFalse
from pythomata.impl.symbolic import SymbolicDFA

""" Optim get_successors() of flloat/pythomata, on the assumption of a determinized and minimzied DFA"""

def get_successor_fast(self: SymbolicDFA, state: int, symbol: PropositionalInterpretation) -> int:
    # if state not in automata.states:
    #     raise ValueError("State not in set of states.")
    # if not automata._is_valid_symbol(symbol):
    #     raise ValueError("Symbol {} is not valid.".format(symbol))
    transition_iterator = self._transition_function.get(state, {}).items()
    for successor, guard in transition_iterator:
        subexpr = guard.subs(symbol)
        subexpr = subexpr.replace(sympy.Symbol, BooleanFalse)
        if subexpr == True:  # noqa: E712
            return successor
    # assert len(successors) < 2, "Transition must be deterministic"
    # return next(iter(successors)) if len(successors) == 1 else None
    raise RuntimeError("get_successor_fast speedup error")

SymbolicDFA.get_successor_fast = get_successor_fast