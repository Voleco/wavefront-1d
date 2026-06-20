import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from itertools import product
from fractions import Fraction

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
# 1. 核心生成算法
# ==========================================
PRIMES = [2, 3, 5, 7]


def generate_wavefront(max_depth):
    """生成深度 <= max_depth 的乘性波前节点及其代数深度"""
    nodes = {}
    ranges = [range(-max_depth, max_depth + 1) for _ in PRIMES]

    for exps in product(*ranges):
        depth = sum(abs(e) for e in exps)
        if depth <= max_depth:
            val = (2 ** exps[0]) * (3 ** exps[1]) * (5 ** exps[2]) * (7 ** exps[3])
            if val not in nodes or depth < nodes[val]:
                nodes[val] = depth
    return nodes


def generate_differences(wavefront_nodes, max_depth):
    """生成差值读出 q = x - w"""
    q_values_by_depth = {k: set() for k in range(0, max_depth + 1)}

    vals = list(wavefront_nodes.keys())
    for i in range(len(vals)):
        for j in range(len(vals)):
            x = vals[i]
            w = vals[j]
            q = x - w
            depth = max(wavefront_nodes[x], wavefront_nodes[w])
            if depth <= max_depth:
                q_values_by_depth[depth].add(q)

    return q_values_by_depth


# ==========================================
# 2. 数据准备
# ==========================================
MAX_DEPTH_NET = 2
MAX_DEPTH_BAR = 3

wavefront = generate_wavefront(MAX_DEPTH_BAR)
differences = generate_differences(wavefront, MAX_DEPTH_BAR)

# ==========================================
# 3. 绘图与排版 (Plotting & Layout)
# ==========================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.3]}
)

# --- Panel A: 乘性波前网络图 ---
G = nx.Graph()
wavefront_net = {v: d for v, d in wavefront.items() if d <= MAX_DEPTH_NET}

# 优化查找逻辑：预先计算四舍五入后的哈希表，避免 O(N^2) 的列表推导式查找
rounded_nodes = {round(k, 8): k for k in wavefront_net.keys()}

for val, depth in wavefront_net.items():
    G.add_node(val, depth=depth)
    if depth > 0:
        for p in PRIMES:
            # 查找乘以 p 的节点
            val_mul = round(val * p, 8)
            if (
                val_mul in rounded_nodes
                and wavefront_net[rounded_nodes[val_mul]] == depth - 1
            ):
                G.add_edge(val, rounded_nodes[val_mul])
            # 查找除以 p 的节点
            val_div = round(val / p, 8)
            if (
                val_div in rounded_nodes
                and wavefront_net[rounded_nodes[val_div]] == depth - 1
            ):
                G.add_edge(val, rounded_nodes[val_div])

# 使用固定的布局算法
pos = nx.kamada_kawai_layout(G)

# 学术风配色：深蓝 -> 中蓝 -> 浅灰蓝
color_map = {0: "#08306b", 1: "#4292c6", 2: "#c6dbef"}
colors = [color_map[G.nodes[n]["depth"]] for n in G.nodes]
sizes = [
    700 if G.nodes[n]["depth"] == 0 else 200 if G.nodes[n]["depth"] == 1 else 40
    for n in G.nodes
]

# 绘制网络
nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.3, edge_color="#7f7f7f", width=1.0)
nx.draw_networkx_nodes(
    G,
    pos,
    ax=ax1,
    node_color=colors,
    node_size=sizes,
    edgecolors="white",
    linewidths=1.0,
)

# 标签处理 (Fraction)
labels = {}
for n in G.nodes:
    if G.nodes[n]["depth"] <= 1:
        frac = Fraction(n).limit_denominator(100)
        if frac.denominator == 1:
            labels[n] = str(frac.numerator)
        else:
            labels[n] = f"{frac.numerator}/{frac.denominator}"

# 深度为 0 的节点字体设为白色，深度为 1 的设为黑色
for n, label in labels.items():
    font_col = "white" if G.nodes[n]["depth"] == 0 else "black"
    nx.draw_networkx_labels(
        G,
        pos,
        {n: label},
        ax=ax1,
        font_size=10,
        font_weight="bold",
        font_color=font_col,
    )

ax1.set_title(r"(a) Multiplicative Wavefront ($k \leq 2$)", loc="left", pad=10)
ax1.axis("off")

# --- Panel B: 一维数轴的密度演化 ---
# 对应 Panel A 的色系，并增加 Depth 3 的颜色
colors_bar = {0: "#08306b", 1: "#4292c6", 2: "#9ecae1", 3: "#deebf7"}
y_offsets = {0: 4, 1: 3, 2: 2, 3: 1}

for depth in range(0, MAX_DEPTH_BAR + 1):
    q_list = list(differences[depth])
    q_filtered = [q for q in q_list if -5 <= q <= 5]

    # 深度越深，线条稍微细一点，体现密度的增加
    lw = 2.0 if depth == 0 else (1.5 if depth == 1 else 1.0)

    ax2.vlines(
        q_filtered,
        ymin=y_offsets[depth] - 0.35,
        ymax=y_offsets[depth] + 0.35,
        color=colors_bar[depth],
        alpha=0.8,
        linewidth=lw,
        label=f"$k={depth}$ (N={len(q_filtered)})",
    )

ax2.set_title(r"(b) Difference Readout $q = x - w$", loc="left", pad=10)
ax2.set_xlabel(r"Real Number Line ($\mathbb{R}$)")
ax2.set_ylabel(r"Generation Depth ($k$)")

# 优化 Y 轴标签
ax2.set_yticks([1, 2, 3, 4])
ax2.set_yticklabels(["$k=3$", "$k=2$", "$k=1$", "$k=0$"])
ax2.set_xlim(-5, 5)
ax2.set_ylim(0.4, 4.6)

# 极简边框与网格
ax2.spines["right"].set_visible(False)
ax2.spines["top"].set_visible(False)
ax2.spines["left"].set_visible(False)  # Y轴仅作为分类，隐藏实体线更好看
ax2.tick_params(axis="y", length=0)  # 隐藏 Y 轴刻度线

ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
ax2.legend(loc="upper right", frameon=False, title="Depth & Points")

plt.tight_layout(w_pad=3.0)

# 取消下方注释即可保存为高清 PDF 或 PNG 用于论文插入
plt.savefig("wavefront_to_continuum.pdf", format="pdf", bbox_inches="tight")
plt.savefig("wavefront_to_continuum.png", format="png", dpi=300, bbox_inches="tight")

# plt.show()
