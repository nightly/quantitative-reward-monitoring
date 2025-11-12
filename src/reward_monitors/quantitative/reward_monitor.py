from src.reward_monitors.quantitative.common import *
from functools import lru_cache
from loguru import logger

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


class RewardMonitor:
    def __init__(self):
        self.S = []  # list of RM states
        self.s1 = None  # initial state
        self.V = {}  # dict of register values
        self.V_initial = {}  # dict of register values before reading in a trace
        self.delta_s = {}  # state-transition function
        self.delta_v = {}  # monitor register update function
        self.r = {} # reward register and reward scale
        self.current_state = 1

    def step(self, fluents):
        # Updating all monitor registers in order, if an update function exists
        if self.current_state in self.delta_v.keys():
            for v in self.V:
                if v in self.delta_v[self.current_state].keys():
                    self.V[v] = self.delta_v[self.current_state][v](self.V, fluents)
        # Doing state transition
        self.current_state = self.delta_s[self.current_state]


    def reward(self):
        if self.r == {}:
            return self.V[list(self.V)[-1]]
        reward = 0
        for v,r in self.r:
            reward += self.V[v]*r
        return reward
    
    def reset(self):
        self.V = self.V_initial.copy()
        self.current_state = self.s1

    def num_states(self) -> int:
        """|S|, number of states."""
        return len(self.S)

    def current_state_index_zero_based(self) -> int:
        """Zero-based index (0..|S|-1) for the *current* state."""
        # States are 1..|S|, so subtract 1
        return int(self.current_state) - 1
    
    def __eq__(self, other):
        if not isinstance(other, RewardMonitor):
            return NotImplemented

        return (
            self.S == other.S and
            self.s1 == other.s1 and
            self.V == other.V and
            self.V_initial == other.V_initial and
            self.delta_s == other.delta_s and
            self.r == other.r and
            equal_update_functions(self.delta_v, other.delta_v)
        )

    def __str__(self):
        from io import StringIO
        buffer = StringIO()
        print_monitor(self, logger_obj=type('Logger', (), {'info': lambda x: buffer.write(x + '\n')}))
        return buffer.getvalue().strip()


# Automatic memorization/caching through lru_cache
# Note that here we add /0 to signify going down a layer, which is useful for debugging, but prevents memoization
@lru_cache(maxsize=128)
def create_monitor(formula, id=""):
    """
    :param id: Unique identifier for differentiating different subformulas with the same name
    :return: Reward monitor that represents the formula
    """
    if isinstance(formula, PropositionalTrue):
        formula_key = f"true{id}"
        monitor = RewardMonitor()
        monitor.S = [1, 2]
        monitor.s1 = 1
        monitor.V = {formula_key: 0}  # Any propositional formula is false on the empty trace
        monitor.delta_s = {1: 2, 2: 2}
        monitor.delta_v = {1: {formula_key: (lambda V, g: 1)}, 2: {}}  # V[true] updated to 1
        monitor.V_initial = monitor.V.copy()
    elif isinstance(formula, PropositionalFalse):
        formula_key = f"false{id}"
        monitor = RewardMonitor()
        monitor.S = [1, 2]
        monitor.s1 = 1
        monitor.V = {formula_key: 0}
        monitor.delta_s = {1: 2, 2: 2}
        monitor.delta_v = {1: {formula_key: (lambda V, g: 0)}, 2: {}}  # V[false] is always 0
        monitor.V_initial = monitor.V.copy()
    elif isinstance(formula, (TrueFormula, FalseFormula)):
        # E.g. a&!a is reduced to False, which is only correct in boolean semantics
        # In quantitative semantics, a&!a is not equal to 0, but to the min between a and 1-a
        raise ValueError('Reduction to True/False only works for boolean semantics.')
    elif isinstance(formula, Atomic):
        formula_key = formula.name + id
        monitor = RewardMonitor()
        monitor.S = [1, 2]
        monitor.s1 = 1
        monitor.V = {formula_key: 0}
        monitor.delta_s = {1: 2, 2: 2}
        # V[formula] updated to g value at state 1, then no more updates
        monitor.delta_v = {1: {formula_key: (lambda V, g: g[formula.name])}, 2: {}}
        monitor.V_initial = monitor.V.copy()
    elif isinstance(formula, Not):
        # We add a /0 symbol to the id, signifying going down a layer
        monitor = create_monitor(formula.argument, id + "/0")
        subformula_key = list(monitor.V.keys())[-1]  # The last register represents the value of the subformula
        formula_key = f"!({subformula_key})"  # The new formula register key has an ! prepended
        if isinstance(formula.argument, (Next, Until, Eventually)):
            # !Xvarphi and !(varphi1Uvarphi2) are true for empty traces
            monitor.V.update({formula_key: 1})
        else:
            monitor.V.update({formula_key: 0})

        for u in monitor.S:
            # The value of the formula is 1 subtracted by the value of the subformula
            monitor.delta_v[u][formula_key] = lambda V, g: 1 - V[subformula_key]
        monitor.V_initial = monitor.V.copy()
    elif isinstance(formula, (And, Or)):
        monitor = RewardMonitor()
        # The id is extended by a unique number for each subformula
        submonitors = [create_monitor(operand, f"{id}/{i}") for i, operand in enumerate(formula.operands)]
        # Last register of each submonitor, which represents final value of that submonitor
        subformula_keys = [list(submonitor.V.keys())[-1] for submonitor in submonitors]
        if isinstance(formula, And):
            formula_key = f"&({','.join(subformula_keys)})"
        else:
            formula_key = f"|({','.join(subformula_keys)})"

        monitor.s1 = 1
        monitor.delta_v = {}

        # All registers are merged into one
        monitor.V = {k: v for submonitor in submonitors for k, v in submonitor.V.items()}
        # The initial formula register value is min/max of subformula register values
        if isinstance(formula, And):
            monitor.V.update({formula_key: min([monitor.V[key] for key in subformula_keys])})
        else:
            monitor.V.update({formula_key: max([monitor.V[key] for key in subformula_keys])})

        # A superstate represents the states you are in for each submonitor
        super_states = {}
        super_state_index = 1
        submonitor_state_indexes = tuple([submonitor.s1 for submonitor in submonitors])
        super_state = {submonitor_state_indexes: super_state_index}
        while submonitor_state_indexes not in super_states:
            super_states.update(super_state)
            monitor.S.append(super_state_index)
            monitor.delta_v[super_state_index] = {}
            if super_state_index != 1:
                monitor.delta_s[super_state_index - 1] = super_state_index
            # Merging the delta_ms for the state super_state_index from all submonitors
            for i, submonitor in enumerate(submonitors):
                u = submonitor_state_indexes[i]
                if u in submonitor.delta_v.keys():
                    monitor.delta_v[super_state_index].update(
                        {k: v for k, v in submonitor.delta_v[u].items()})
            if isinstance(formula, And):
                # The value of "and" is the minimum between the values of the subformulas
                monitor.delta_v[super_state_index][formula_key] = lambda V, g: min([V[key] for key in subformula_keys])
            else:
                # The value of "or" is the maximum between the values of the subformulas
                monitor.delta_v[super_state_index][formula_key] = lambda V, g: max([V[key] for key in subformula_keys])

            super_state_index += 1
            submonitor_state_indexes = \
                tuple([submonitor.delta_s[submonitor_state_indexes[i]] for i, submonitor in enumerate(submonitors)])
            super_state = {submonitor_state_indexes: super_state_index}

        monitor.delta_s[super_state_index - 1] = super_states[submonitor_state_indexes]

        monitor.V_initial = monitor.V.copy()

    elif isinstance(formula, (Next, WeakNext)):
        # This follows the case of Atomic. Essentially, Next is the same as Atomic, but the way you perform `step()`
        # changes. That is, a purely atomic formula should be stepped on the initial state and a Next or future monitor
        # should be stepped on s and s'. This could be programmed a bit more cleanly.
        submonitor = create_monitor(formula.argument, id + "/0")
        monitor = RewardMonitor()
        monitor.S = [1, 2]
        monitor.s1 = 1
        monitor.V = {formula_key: 0}
        monitor.delta_s = {1: 2, 2: 2}
        # V[formula] updated to g value at state 1, then no more updates
        monitor.delta_v = {1: {formula_key: (lambda V, g: g[formula.name])}, 2: {}}
        monitor.V_initial = monitor.V.copy()
        
    elif isinstance(formula, Always):
        if isinstance(formula.argument, Eventually):
            # We add a /0 symbol to the id, signifying going down a layer
            monitor = create_monitor(formula.argument.argument, id + "/0")
            subformula_key = list(monitor.V.keys())[-1] 
            formula_key = f"G(F({subformula_key}))"
            monitor.V.update({formula_key: 0})
            for u in monitor.S:
                monitor.delta_v[u][formula_key] = lambda V, g: V[subformula_key]

            if len(monitor.S)>1:
                monitor.delta_s[monitor.S[-1]]=monitor.S[-2]
                monitor.delta_v[monitor.S[-1]].update(monitor.delta_v[monitor.S[-2]])
            
            monitor.V_initial = monitor.V.copy()
        else:            
            # We add a /0 symbol to the id, signifying going down a layer
            monitor = create_monitor(formula.argument, id + "/0")
            subformula_key = list(monitor.V.keys())[-1]  # The last register represents the value of the subformula
            formula_key = f"G({subformula_key})"  

            monitor.V.update({formula_key: 1})

            for u in monitor.S:
                # The value of the formula is 1 subtracted by the value of the subformula
                monitor.delta_v[u][formula_key] = lambda V, g: min(V[formula_key],V[subformula_key])

            if len(monitor.S)>1:
                monitor.delta_s[monitor.S[-1]]=monitor.S[-2]

            monitor.delta_v[monitor.S[-1]].update(monitor.delta_v[monitor.S[-2]])
            
            monitor.V_initial = monitor.V.copy()

    elif isinstance(formula, Eventually):
        if isinstance(formula.argument, Always):
            monitor = create_monitor(formula.argument.argument, id + "/0")
            subformula_key = list(monitor.V.keys())[-1] 
            formula_key = f"F(G({subformula_key}))"
            monitor.V.update({formula_key: 0})
            for u in monitor.S:
                monitor.delta_v[u][formula_key] = lambda V, g: V[subformula_key]

            if len(monitor.S)>1:
                monitor.delta_s[monitor.S[-1]]=monitor.S[-2]
                monitor.delta_v[monitor.S[-1]].update(monitor.delta_v[monitor.S[-2]])
            
            monitor.V_initial = monitor.V.copy()
        else:            
            # We add a /0 symbol to the id, signifying going down a layer
            monitor = create_monitor(formula.argument, id + "/0")
            subformula_key = list(monitor.V.keys())[-1]  # The last register represents the value of the subformula
            formula_key = f"F({subformula_key})"  # The new formula register key has an ! prepended

            monitor.V.update({formula_key: 0})

            for u in monitor.S:
                # The value of the formula is 1 subtracted by the value of the subformula
                monitor.delta_v[u][formula_key] = lambda V, g: max(V[formula_key],V[subformula_key])

            if len(monitor.S)>1:
                monitor.delta_s[monitor.S[-1]]=monitor.S[-2]
            
            monitor.delta_v[monitor.S[-1]].update(monitor.delta_v[monitor.S[-2]])
            
            monitor.V_initial = monitor.V.copy()

    elif isinstance(formula, (Until, Release)):
        monitor = RewardMonitor()
        # The id is extended by a unique number for each subformula
        submonitors = []
        for i, operand in enumerate(formula.operands):
            if i == 0:
                submonitors.append(create_monitor(Always(operand), f"{id}/{i}"))
            else:
                submonitors.append(create_monitor(Eventually(operand), f"{id}/{i}"))
        # Last register of each submonitor, which represents final value of that submonitor
        subformula_keys = [list(submonitor.V.keys())[-1] for submonitor in submonitors]
        if isinstance(formula, Until):
            formula_key = f"U({','.join(subformula_keys)})"
        else:
            formula_key = f"R({','.join(subformula_keys)})"

        monitor.s1 = 1
        monitor.delta_v = {}

        # All registers are merged into one
        monitor.V = {k: v for submonitor in submonitors for k, v in submonitor.V.items()}
        # The initial formula register value is min/max of subformula register values
        if isinstance(formula, Until):
            monitor.V.update({formula_key: 0})
        else:
            monitor.V.update({formula_key: 1})

        # A superstate represents the states you are in for each submonitor
        super_states = {}
        super_state_index = 1
        submonitor_state_indexes = tuple([submonitor.s1 for submonitor in submonitors])
        super_state = {submonitor_state_indexes: super_state_index}
        while submonitor_state_indexes not in super_states:
            super_states.update(super_state)
            monitor.S.append(super_state_index)
            monitor.delta_v[super_state_index] = {}
            if super_state_index != 1:
                monitor.delta_s[super_state_index - 1] = super_state_index
            # Merging the delta_ms for the state super_state_index from all submonitors
            for i, submonitor in enumerate(submonitors):
                u = submonitor_state_indexes[i]
                if u in submonitor.delta_v.keys():
                    monitor.delta_v[super_state_index].update(
                        {k: v for k, v in submonitor.delta_v[u].items()})
            if isinstance(formula, Until):
                monitor.delta_v[super_state_index][formula_key] = lambda V, g: max(min([V[key] for key in subformula_keys]),V[formula_key])
            else:
                monitor.delta_v[super_state_index][formula_key] = lambda V, g: min(max([V[key] for key in subformula_keys]),V[formula_key])

            super_state_index += 1
            submonitor_state_indexes = \
                tuple([submonitor.delta_s[submonitor_state_indexes[i]] for i, submonitor in enumerate(submonitors)])
            super_state = {submonitor_state_indexes: super_state_index}

        monitor.delta_s[super_state_index - 1] = super_states[submonitor_state_indexes]

        monitor.V_initial = monitor.V.copy()



    return monitor
    


def combine_two_monitors(monitor1, r1, monitor2, r2, multiple):
    size1 = len(monitor1.S)
    size2 = len(monitor2.S)
    rm = RewardMonitor()
    for i in range(size1*size2):
        rm.S.append(i+1)
    rm.s1 = 1
    rm.V = monitor1.V|monitor2.V
    rm.V_initial = rm.V.copy()
    for i in range(1,size1+1):
        for j in range(1,size2+1):
            a = monitor1.delta_s[i]
            b = monitor2.delta_s[j]
            rm.delta_s[(i-1)*size2+j] = (a-1)*size2+b
    for i in range(1,size1+1):
        for j in range(1,size2+1):
            fa = monitor1.delta_v[i]
            fb = monitor2.delta_v[j]
            rm.delta_v[(i-1)*size2+j] = fa|fb
    rm.reward = lambda: rm.V[list(monitor1.V)[-1]]*r1 + rm.V[list(monitor2.V)[-1]]*r2

    # combine exactly two single monitors
    if not multiple:
        rm.r = [(list(monitor1.V)[-1],r1),(list(monitor2.V)[-1],r2)]
    # monitor1 is already composite
    else:
        rm.r = monitor1.r+[(list(monitor2.V)[-1],r2)]
    return rm


def combine_monitors(pairs):
    monitor1,r1 = pairs[0]

    if len(pairs) == 1:
        logger.info("Handling single-spec case")

        last_key = list(monitor1.V)[-1]
        monitor1.r = [(last_key, r1)]
        monitor1.reward = lambda: monitor1.V[last_key] * r1
        return monitor1

    for i in range(1,len(pairs)):
        monitor2, r2 = pairs[i]
        monitor1 = combine_two_monitors(monitor1, r1, monitor2, r2, i!=1)
        
    monitor1.reward = lambda: sum([monitor1.V[v]*r for (v,r) in monitor1.r])
    
    return monitor1