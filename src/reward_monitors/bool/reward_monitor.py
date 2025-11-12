from typing import List, Any
import gymnasium as gym
import graphviz 
from flloat.parser.ltlf import LTLfParser

from src.reward_monitors.common import *

class BoolMonitor():
    def __init__(self, formula_str: str, reward_value: float):
        self.reward_value = reward_value
        self.cache = {}

        self.formula = LTLfParser()(formula_str)
        self.automaton = self.formula.to_automaton()
        self.current_state = self.automaton.initial_state

    def step(self, fluents):
        key = (
            self.current_state,
            frozenset(k for k, v in fluents.items() if bool(v))
        )
        if key in self.cache:
            self.current_state = self.cache[key]
        else:
            self.current_state = self.automaton.get_successor(self.current_state, fluents)
            self.cache[key] = self.current_state
        
    def reset(self):
        self.cache = {}
        self.current_state = self.automaton.initial_state

    def reward(self):
        reward = 0
        if self.current_state in self.automaton.accepting_states:
            reward = self.reward_value
        else:
            reward = 0
        return reward
    
    # ---- state queries ----
    def current_state_index(self) -> int:
        """
        Zero-based integer index of the current automaton state (in 0..|S|-1).
        """
        return self.current_state

    def num_states(self) -> int:
        """
        |S|, the number of automaton states.
        """
        return len(self.automaton.states)
    
    # ---- export & visualisation ----
    def export(self, to_file = True, dir="exports", filename="bool_rm.dot") -> graphviz.Digraph:
        graph = self.automaton.to_graphviz()
        if to_file:
            graph.render(f"{dir}/{filename}")
        return graph

    def print_monitor(self, logger_obj = None):
        output = logger_obj.info if logger_obj else print
        output(f"Boolean monitor for formula: {self.formula}")
        output(f"Automaton's set of states: {self.automaton.states}")
        output(f"Automaton's set of accepting states states: {self.automaton.accepting_states}")
        output(f"Automaton's transitions: {self.automaton.get_transitions()}")

    def __str__(self):
        from io import StringIO
        buffer = StringIO()
        self.print_monitor(logger_obj=type('Logger', (), {'info': lambda x: buffer.write(x + '\n')}))
        return buffer.getvalue().strip()