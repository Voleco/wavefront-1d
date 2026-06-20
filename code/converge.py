import matplotlib.pyplot as plt
import numpy as np
from itertools import product
import bisect

# ==========================================
# 0. 论文级图表全局设置 (Publication Settings)
# ==========================================
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.5,
    }
)

# ==========================================
# 1. 核心算法：生成波前与寻找戴德金截断界限
# ==========================================
PRIMES = [2, 3, 5, 7]
TARGET = 4.66920160910299067  # 费根鲍姆常数 (Feigenbaum constant)
MAX_DEPTH = 7


def generate_wavefront_by_depth(max_depth):
    nodes_by_depth = {k: set() for k in range(max_depth + 1)}
    ranges = [range(-max_depth, max_depth + 1) for _ in PRIMES]

    for exps in product(*ranges):
        depth = sum(abs(e) for e in exps)
        if depth <= max_depth:
            val = (2 ** exps[0]) * (3 ** exps[1]) * (5 ** exps[2]) * (7 ** exps[3])
            nodes_by_depth[depth].add(val)

    cumulative_nodes = {0: nodes_by_depth[0]}
    for k in range(1, max_depth + 1):
        cumulative_nodes[k] = cumulative_nodes[k - 1].union(nodes_by_depth[k])
    return cumulative_nodes


def find_dedekind_bounds_fast(wavefront_nodes, target):
    vals = sorted(list(wavefront_nodes))
    best_lower = -float("inf")
    best_upper = float("inf")

    for w in vals:
        ideal_x = w + target
        idx = bisect.bisect_left(vals, ideal_x)

        if idx > 0:
            x_lower = vals[idx - 1]
            q_lower = x_lower - w
            if q_lower <= target and q_lower > best_lower:
                best_lower = q_lower

        if idx < len(vals):
            x_upper = vals[idx]
            q_upper = x_upper - w
            if q_upper >= target and q_upper < best_upper:
                best_upper = q_upper

    return best_lower, best_upper


wavefronts = generate_wavefront_by_depth(MAX_DEPTH)
bounds = {}
for k in range(1, MAX_DEPTH + 1):
    bounds[k] = find_dedekind_bounds_fast(wavefronts[k], TARGET)

# ==========================================
# 2. 绘图与排版 (Plotting & Layout)
# ==========================================
# 调整 width_ratios 压缩右图宽度，从而缩小右图 X 轴刻度间距
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.6, 1]}
)

# --- Panel A: 区间嵌套图 (Nested Intervals) ---
cmap = plt.get_cmap("Blues")
colors = [cmap(0.4 + 0.6 * (i / MAX_DEPTH)) for i in range(MAX_DEPTH)]

ax1.axvline(
    x=TARGET,
    color="#8B0000",
    linestyle="--",
    linewidth=1.5,
    zorder=1,
    label=r"Target $\delta \approx 4.6692$",
)

for k in range(1, MAX_DEPTH + 1):
    L, U = bounds[k]
    y_pos = MAX_DEPTH - k + 1

    ax1.hlines(y_pos, L, U, color=colors[k - 1], linewidth=3.5, zorder=2)
    ax1.plot(
        [L, U],
        [y_pos, y_pos],
        marker="|",
        color="black",
        markersize=12,
        markeredgewidth=1.5,
        zorder=3,
    )

    ax1.text(
        bounds[1][0] - 0.05, y_pos, f"$k={k}$", ha="right", va="center", fontsize=11
    )

# 缩短标题文字
ax1.set_title(r"(a) Nested Intervals Approx. $\delta$", loc="left", pad=10)
ax1.set_xlabel(r"Real Number Line ($\mathbb{R}$)")
ax1.set_yticks([])
ax1.spines["left"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.spines["top"].set_visible(False)

margin_x = (bounds[1][1] - bounds[1][0]) * 0.1
ax1.set_xlim(bounds[1][0] - margin_x - 0.1, bounds[1][1] + margin_x)
ax1.legend(loc="upper right", frameon=False)
ax1.grid(True, axis="x", linestyle="--", alpha=0.4)

# --- Panel B: 误差衰减图 (Log Scale) ---
depths = list(range(1, MAX_DEPTH + 1))
errors = [bounds[k][1] - bounds[k][0] for k in depths]

ax2.plot(
    depths,
    errors,
    marker="o",
    linestyle="-",
    color="#2F4F4F",
    linewidth=1.5,
    markersize=7,
    markerfacecolor="white",
    markeredgewidth=1.5,
)

# 补全公式，精简标题
ax2.set_title(r"(b) Width $\Delta_k = U_k - L_k$", loc="left", pad=10)
ax2.set_xlabel(r"Generation Depth ($k$)")
ax2.set_ylabel(r"Error Width (Log Scale)")

ax2.set_yscale("log")
ax2.set_xticks(depths)

ax2.grid(True, which="major", linestyle="-", alpha=0.3)
ax2.grid(True, which="minor", linestyle=":", alpha=0.2)

ax2.spines["right"].set_visible(False)
ax2.spines["top"].set_visible(False)

# 增加 w_pad 强制拉开两个子图的间距，防止 Y 轴标签重叠
plt.tight_layout(w_pad=4.0)

plt.savefig("dedekind_filter_feigenbaum.pdf", format="pdf", bbox_inches="tight")
plt.savefig(
    "dedekind_filter_feigenbaum.png", format="png", dpi=300, bbox_inches="tight"
)

plt.show()
