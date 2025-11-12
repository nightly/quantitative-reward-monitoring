import sys
from loguru import logger
from pathlib import Path
from typing import List

FMT = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {extra[prefix]} {message}"

def setup_logging(export_dir: str, *, log_level: str = "INFO") -> List[int]:
    Path(export_dir).mkdir(parents=True, exist_ok=True)

    logger.configure(extra={"prefix": ""})

    sink_ids: List[int] = [
        logger.add(f"{export_dir}/output.log",
                   format=FMT,
                   colorize=True,
                   level=log_level,
                   mode="w"),
        logger.add(sys.stdout,
                   format=FMT,
                   colorize=True,
                   level=log_level),
        logger.add(sys.stderr,
                   format=FMT,
                   colorize=True,
                   level="ERROR"),   # only ERROR & above
    ]
    return sink_ids

def reset_logging(sink_ids):
    for id in sink_ids:
        logger.remove(id)
