import builtins
import inspect
import textwrap

def print_monitor(rfsm, logger_obj=None):
    # Prefer logger.info if it exists and is callable; otherwise use the real built-in print
    output = getattr(logger_obj, "info", None)
    output = output if callable(output) else builtins.print

    output(f"Set of states: {rfsm.S}")
    output(f"Initial state: {rfsm.s1}")
    output(f"Set (dict) of register-value pairs: {rfsm.V}")
    output(f"Initial state of register-value pairs: {rfsm.V_initial}")
    output(f"State-transition function: {rfsm.delta_s}")

    output("Register update function (delta_v):")
    for state, reg_updates in rfsm.delta_v.items():
        output(f"  State {state}:")
        for reg, func in reg_updates.items():
            try:
                src = inspect.getsource(func)
                src = textwrap.dedent(src).strip()
            except Exception:
                # getsource can fail for lambdas/interactive defs; fall back
                src = repr(func)
            output(f"    {reg} -> {src}")

    output(f"Reward register and reward scale: {rfsm.r}")