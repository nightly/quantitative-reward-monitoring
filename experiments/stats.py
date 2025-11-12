from loguru import logger
from typing import Any
import numpy as np

def stats_to_text(active_env, stats):
    
    logger.info(f"Statistics for {active_env.value}")
    logger.info(f"Boolean reward monitor construction time (mean): {stats['mean_bool_construction_time']}")
    logger.info(f"Quantitative reward monitor construction time (mean): {stats['mean_quant_construction_time']}")

    logger.info(f"""Base reward function, mean convergence episode: {stats['mean_converged_ep_base']},
           with std: {stats['std_converged_ep_base']},
           mean convergence time (seconds): {stats['mean_converged_time_base']}, with std: {stats['std_converged_time_base']},
           and mean task completion %: {stats['mean_task_completion_base']}.    
           """)
    
    logger.info(f"""Boolean reward monitor, mean convergence episode: {stats['mean_converged_ep_bool']},
            with std: {stats['std_converged_ep_bool']},
            mean convergence time (seconds): {stats['mean_converged_time_bool']}, with std: {stats['std_converged_time_bool']},
            and mean task completion %: {stats['mean_task_completion_bool']}.    
        """)
    
    logger.info(f"""Quantitative reward monitor, mean convergence episode: {stats['mean_converged_ep_quant']},
           with std: {stats['std_converged_ep_quant']},
           mean convergence time (seconds): {stats['mean_converged_time_quant']}, with std: {stats['std_converged_time_quant']},
           and mean task completion %: {stats['mean_task_completion_quant']}.    
        """)