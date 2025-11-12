from __future__ import annotations

import inspect
import os
from typing import Any, List
from pathlib import Path

from graphviz import Digraph

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _get_func_source(fn: Any) -> str:
    """Return the *full* (whitespace-compressed) source of *fn* for labeling."""
    try:
        src = inspect.getsource(fn).strip()
        # Collapse excess whitespace/newlines for a cleaner one‑liner
        src = " ".join(src.split())
    except (OSError, TypeError):  # source not available – fallback
        src = str(fn)
    return src


# ---------------------------------------------------------------------------
# Main exporter
# ---------------------------------------------------------------------------

def export_rfsm(
    rfsm: Any,
    *,
    to_file: bool = True,
    dir: str = "exports",
    filename: str = "bool_rm",
) -> Digraph:
    """Visualise *rfsm* as a GraphViz digraph with grouped register updates.

    Parameters
    ----------
    rfsm
        Monitor / Reward-FSM object to visualise (must expose ``S``, ``s1``,
        ``delta_s``, and ``delta_v`` as per your monitor API).
    to_file
        When *True* (default) write the DOT source to ``dir/filename``.
    dir, filename
        Location for the DOT file when *to_file* is enabled.

    Returns
    -------
    graphviz.Digraph
        The constructed graph so callers may further tweak or render it.
    """

    # --------------------------- basic graph setup ---------------------------
    dot = Digraph("reward_fsm", comment="Reward FSM")
    dot.attr(rankdir="TB", nodesep="0.4", ranksep="0.8")
    dot.attr("node", fontsize="12", fontname="Helvetica")

    # ------------------------- create state nodes ---------------------------
    for state in rfsm.S:
        sid = f"s{state}"
        attrs = {
            "label": f"State {state}",
            "shape": "circle",
            "style": "filled",
            "fillcolor": "lightblue",
        }
        if state == getattr(rfsm, "s1", None):  # highlight initial
            attrs.update({"shape": "doublecircle", "fillcolor": "palegreen", "penwidth": "2"})
        dot.node(sid, **attrs)

    # --------------------------- transitions -------------------------------
    for src, dest in getattr(rfsm, "delta_s", {}).items():
        dot.edge(f"s{src}", f"s{dest}")

    # --------------------- grouped register‑update boxes -------------------
    update_node_ids: List[str] = []
    for state, updates in getattr(rfsm, "delta_v", {}).items():
        uid = f"u{state}"
        update_node_ids.append(uid)

        # Build multi‑line label: each update on its own line, left‑justified (\l)
        lines = [f"{reg} := {_get_func_source(fn)}" for reg, fn in updates.items()]
        label = "\\l".join(lines) + "\\l"  # left‑aligned line breaks

        dot.node(
            uid,
            label=label,
            shape="box",
            style="rounded,filled",
            fillcolor="lightyellow",
            fontname="monospace",
            fontsize="10",
            align="left",
        )
        # connect state → box (dashed, no arrowhead)
        dot.edge(f"s{state}", uid, arrowhead="none", style="dashed")

    # Force all update boxes to share the same rank (bottom grid‑like layout)
    if update_node_ids:
        with dot.subgraph(name="cluster_updates") as sg:
            sg.attr(rank="same")
            for uid in update_node_ids:
                sg.node(uid)

    # ------------------------- optional file output ------------------------
    if to_file:
        os.makedirs(dir, exist_ok=True)

        base = Path(filename).stem
        dot_path = os.path.join(dir, f"{base}.dot")
        # pdf_path = os.path.join(dir, f"{base}.pdf")
        
        dot.save(dot_path)
        dot.render(
            filename=base,
            directory=dir,
            format="pdf",
            cleanup=True
        )

    return dot