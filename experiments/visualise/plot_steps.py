from src.core.graph import *
from experiments import *
""" Step-based training, rather than a fixed episode count. """

def plot_cumulative_rewards_steps(stats, active_env: Any, results: Results, params: Any, dir: str) -> Figure:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_title(f"{active_env.value}'s Cumulative Rewards")
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')

    # Build x from the length of each y-series (not from the total .size of the raw arrays)
    x_base  = list(range(len(stats["mean_rewards_base"])))
    x_bool  = list(range(len(stats["mean_rewards_bool"])))
    x_quant = list(range(len(stats["mean_rewards_quant"])))

    ax.plot(x_base,  stats["mean_rewards_base"],  label = "Handcrafted Reward Fn")
    ax.plot(x_bool,  stats["mean_rewards_bool"],  label = "Boolean Reward Monitor")
    ax.plot(x_quant, stats["mean_rewards_quant"], label = "Quantitative Reward Monitor")

    ax.fill_between(x_base,
                    stats["mean_rewards_base"] - stats["std_rewards_base"],
                    stats["mean_rewards_base"] + stats["std_rewards_base"],
                    alpha=0.3)
    ax.fill_between(x_bool,
                    stats["mean_rewards_bool"] - stats["std_rewards_bool"],
                    stats["mean_rewards_bool"] + stats["std_rewards_bool"],
                    alpha=0.3)
    ax.fill_between(x_quant,
                    stats["mean_rewards_quant"] - stats["std_rewards_quant"],
                    stats["mean_rewards_quant"] + stats["std_rewards_quant"],
                    alpha=0.3)

    ax.legend()
    fig.savefig(f'{dir}/rewards.pdf', format='pdf')
    fig.savefig(f'{dir}/rewards.pgf', format='pgf')
    
    plt.show()
    return fig

def plot_task_completion_steps(stats, active_env: Any, results: Results, params: Any, dir: str) -> Figure:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_title(f"{active_env.value}'s Task Completion")
    ax.set_xlabel('Episode')
    ax.set_ylabel('Task Completion (%)')
    
    x_base  = list(range(len(stats["mean_task_completion_base"])))
    x_bool  = list(range(len(stats["mean_task_completion_bool"])))
    x_quant = list(range(len(stats["mean_task_completion_quant"])))

    ax.plot(x_base,  stats["mean_task_completion_base"],  label = "Handcrafted Reward Fn")
    ax.plot(x_bool,  stats["mean_task_completion_bool"],  label = "Boolean Reward Monitor")
    ax.plot(x_quant, stats["mean_task_completion_quant"], label = "Quantitative Reward Monitor")


    ax.fill_between(x_base,
                    stats["mean_task_completion_base"] - stats["std_task_completion_base"],
                    stats["mean_task_completion_base"] + stats["std_task_completion_base"],
                    alpha=0.3)
    ax.fill_between(x_bool,
                    stats["mean_task_completion_bool"] - stats["std_task_completion_bool"],
                    stats["mean_task_completion_bool"] + stats["std_task_completion_bool"],
                    alpha=0.3)
    ax.fill_between(x_quant,
                    stats["mean_task_completion_quant"] - stats["std_task_completion_quant"],
                    stats["mean_task_completion_quant"] + stats["std_task_completion_quant"],
                    alpha=0.3)

    ax.legend()
    fig.savefig(f'{dir}/task_completion.pdf', format='pdf')
    fig.savefig(f'{dir}/task_completion.pgf', format='pgf')
    
    plt.show()
    return fig