"""共享绘图样式 — 红色系 / 简洁 / 无标题 / 无网格"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED_DARK = "#B2182B"
RED_MID = "#D6604D"
RED_LIGHT = "#F4A582"
RED_BG = "#FDDBC7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.grid": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "text.usetex": False,
})
