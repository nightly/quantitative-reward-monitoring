import matplotlib
matplotlib.use("pgf")
# matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "font.family": "serif",
    # Any other LaTeX-level customizations
})

import seaborn as sns
# Theming graph
sns.set_theme(style="darkgrid",
              context="talk", # Larger base sizes than 'paper'
              font_scale=1.5,
              rc={ 
                "grid.color": "0.8",      # 0 = black, 1 = white
                "grid.linewidth": 1.2,
                "axes.xmargin": 0,
                "figure.autolayout": True,
            }
)        