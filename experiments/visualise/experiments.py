from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict
from dataclasses import dataclass

import numpy as np

@dataclass
class Experiment:
    name: str
    data_dict: Dict[str, np.ndarray]
    num_eps: int


def _tidy_name(name: str) -> str:
    """Convert *snake_case* or *kebab-case* directory names to *Title Case*."""
    return name.replace("_", " ").replace("-", " ").title()

def collate_all_experiments(root: Path | str = "exports", filter="default") -> List[Experiment]:
    """Return a list of triples (title, data_dict, num_eps) for each experiment.

    Returns an Experiment dataclass
    """
    allowed = None
    if filter == "default":
        allowed = {"toy", "safety_gridworlds", "classic", "box2d"}
    elif filter == "episodic":
        allowed = {"toy", "safety_gridworlds"}
    elif filter == "steps":
        allowed = {"classic", "box2d"}
    else:
        raise ValueError("Unsupported filter type")
    
    root = Path(root)

    experiments: List[Tuple[str, Dict[str, np.ndarray], int]] = []

    for x_dir in root.iterdir():
        if not x_dir.is_dir() or x_dir.name not in allowed:
            continue

        for y_dir in x_dir.iterdir():
            reward_file = y_dir / "reward_log.npz"
            if reward_file.is_file():
                # Load the `.npz` file into a regular Python dict of arrays
                with np.load(reward_file) as arr:
                    data_dict = {k: arr[k] for k in arr.files}

                title = _tidy_name(y_dir.name) 
                num_eps = int(data_dict.get("mean_rewards_base", np.empty(0)).shape[0])

                experiments.append(Experiment(name=title, data_dict=data_dict, num_eps=num_eps))

    return experiments

def find_all_experiments_names(root: Path | str = "exports") -> list[Path]:
    allowed = {"toy", "safety_gridworlds"}
    root = Path(root)

    experiments: list[Path] = []
    for x_dir in root.iterdir():
        if not x_dir.is_dir() or x_dir.name not in allowed:
            continue
        for y_dir in x_dir.iterdir():
            reward_file = y_dir / "reward_log.npz"
            if reward_file.is_file():
                experiments.append(y_dir)

    return experiments