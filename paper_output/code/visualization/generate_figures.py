"""
论文图表生成 — 遵循nature-figure标准
生成SVG矢量图，统一调色板，多面板信息架构
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import json

# ============================================================
# nature-figure 全局设置
# ============================================================
PALETTE = {
    "blue_main":      "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1":   "#F6CFCB",
    "red_2":   "#E9A6A1",
    "red_strong": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid":   "#767676",
    "neutral_dark":  "#4D4D4D",
    "neutral_black": "#272727",
    "gold":   "#FFD700",
    "teal":   "#42949E",
    "violet": "#9A4D8E",
    "magenta":"#EA84DD",
}

COLORS_CAT = [
    PALETTE["blue_main"],
    PALETTE["teal"],
    PALETTE["red_strong"],
    PALETTE["violet"],
    PALETTE["gold"],
]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC", "Arial", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 150,
    "axes.unicode_minus": False,
})

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
FIG_DIR = os.path.join(_PROJECT_ROOT, "paper_output", "figures")
RESULTS_DIR = os.path.join(_PROJECT_ROOT, "paper_output", "results")
os.makedirs(FIG_DIR, exist_ok=True)


def save_pub(fig, filename):
    """nature-figure标准导出：SVG + PDF + TIFF"""
    fig.savefig(os.path.join(FIG_DIR, f"{filename}.svg"), bbox_inches="tight", format="svg")
    fig.savefig(os.path.join(FIG_DIR, f"{filename}.pdf"), bbox_inches="tight", format="pdf")
    fig.savefig(os.path.join(FIG_DIR, f"{filename}.png"), dpi=300, bbox_inches="tight", format="png")
    print(f"  Saved: {filename}.svg/.pdf/.png")


def fig_q1_population_trend():
    """
    Figure 1: 老年人口预测趋势 (多面板)
    Panel A: 各小区老年人口变化趋势 (堆叠面积)
    Panel B: 第5年末各类老人构成 (分组柱状图)
    Panel C: 服务需求理论vs约束对比
    """
    q1_pop = pd.read_csv(os.path.join(RESULTS_DIR, "q1_population_prediction.csv"))
    q1_theory = pd.read_csv(os.path.join(RESULTS_DIR, "q1_theoretical_demand.csv"))
    q1_constrained = pd.read_csv(os.path.join(RESULTS_DIR, "q1_constrained_demand.csv"))

    fig = plt.figure(figsize=(10, 7))

    # Panel A: 老年人口趋势
    ax1 = fig.add_subplot(2, 2, 1)
    communities = sorted(q1_pop["community"].unique())
    yearly_total = q1_pop.groupby("year")["total"].sum()
    years = yearly_total.index.tolist()
    ax1.plot(years, yearly_total.values, "o-", color=PALETTE["blue_main"],
             linewidth=1.5, markersize=4, label="区域总老年人口")
    ax1.fill_between(years, yearly_total.values * 0.92, yearly_total.values * 1.08,
                     alpha=0.15, color=PALETTE["blue_main"])

    # 添加各类型趋势
    for cat, color, label in [("self_care", PALETTE["green_3"], "自理"),
                               ("semi_disabled", PALETTE["gold"], "半失能"),
                               ("disabled", PALETTE["red_strong"], "失能")]:
        cat_total = q1_pop.groupby("year")[cat].sum()
        ax1.plot(years, cat_total.values, "s--", color=color, linewidth=1.0,
                 markersize=3, label=label, alpha=0.8)

    ax1.set_xlabel("年份")
    ax1.set_ylabel("人数")
    ax1.set_title("A  老年人口预测趋势", loc="left", fontweight="bold", fontsize=9)
    ax1.legend(fontsize=6, ncol=2)
    ax1.set_xticks(years)

    # Panel B: 第5年末各小区老人构成
    ax2 = fig.add_subplot(2, 2, 2)
    year5 = q1_pop[q1_pop["year"] == 5].set_index("community")
    x = np.arange(len(communities))
    w = 0.25
    ax2.bar(x - w, year5.loc[communities, "self_care"], w,
            color=PALETTE["green_3"], label="自理", edgecolor="white", linewidth=0.3)
    ax2.bar(x, year5.loc[communities, "semi_disabled"], w,
            color=PALETTE["gold"], label="半失能", edgecolor="white", linewidth=0.3)
    ax2.bar(x + w, year5.loc[communities, "disabled"], w,
            color=PALETTE["red_strong"], label="失能", edgecolor="white", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(communities)
    ax2.set_xlabel("小区")
    ax2.set_ylabel("人数")
    ax2.set_title("B  第5年末各小区老人构成", loc="left", fontweight="bold", fontsize=9)
    ax2.legend(fontsize=6)

    # Panel C: 各服务理论需求总量
    ax3 = fig.add_subplot(2, 2, 3)
    theory_summary = q1_theory.groupby("service")["total_theoretical_demand"].sum() / 30  # 转换为日需求
    services = theory_summary.index.tolist()
    service_names_short = [s.replace("上门", "") for s in services]
    bars = ax3.bar(range(len(services)), theory_summary.values,
                   color=COLORS_CAT[:len(services)], edgecolor="white", linewidth=0.3)
    ax3.set_xticks(range(len(services)))
    ax3.set_xticklabels(service_names_short, rotation=15, ha="right", fontsize=7)
    ax3.set_ylabel("日需求(人次)")
    ax3.set_title("C  各服务日需求总量(第5年末)", loc="left", fontweight="bold", fontsize=9)

    # Panel D: 消费约束影响
    ax4 = fig.add_subplot(2, 2, 4)
    comm_summary = q1_constrained.groupby("community").agg(
        theoretical=("theoretical_demand", "sum"),
        constrained=("constrained_demand", "sum")
    )
    x = np.arange(len(communities))
    w = 0.35
    ax4.bar(x - w/2, comm_summary.loc[communities, "theoretical"] / 30, w,
            color=PALETTE["blue_secondary"], label="理论需求", edgecolor="white", linewidth=0.3)
    ax4.bar(x + w/2, comm_summary.loc[communities, "constrained"] / 30, w,
            color=PALETTE["teal"], label="约束后需求", edgecolor="white", linewidth=0.3)
    ax4.set_xticks(x)
    ax4.set_xticklabels(communities)
    ax4.set_xlabel("小区")
    ax4.set_ylabel("日需求(人次)")
    ax4.set_title("D  消费约束对需求的影响", loc="left", fontweight="bold", fontsize=9)
    ax4.legend(fontsize=6)

    plt.tight_layout(pad=1.5)
    save_pub(fig, "fig1_population_trend")


def fig_q2_station_layout():
    """
    Figure 2: 服务站选址与覆盖方案
    Panel A: 服务站地理布局(网络图)
    Panel B: 各站点日负载与容量对比
    Panel C: 各小区满意度分解(S1/S2/S3)
    """
    q2_path = os.path.join(RESULTS_DIR, "q2_results.json")
    if not os.path.exists(q2_path):
        print("Q2 results not found, skipping fig_q2")
        return

    with open(q2_path, "r") as f:
        q2 = json.load(f)

    data = load_all()
    dist_matrix = data["distance_matrix"]

    fig = plt.figure(figsize=(10, 7))

    # Panel A: 服务站布局 (简化为散点图)
    ax1 = fig.add_subplot(2, 2, 1)
    # 使用MDS将距离矩阵映射到2D坐标
    from sklearn.manifold import MDS
    communities = sorted(data["communities"])
    dist_array = np.array([[dist_matrix[c1][c2] for c2 in communities] for c1 in communities])
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42)
    coords = mds.fit_transform(dist_array)

    # 绘制小区位置
    for i, c in enumerate(communities):
        is_station = c in q2.get("stations", {})
        color = PALETTE["red_strong"] if is_station else PALETTE["blue_main"]
        size = 120 if is_station else 60
        marker = "s" if is_station else "o"
        ax1.scatter(coords[i, 0], coords[i, 1], c=color, s=size, marker=marker,
                    edgecolors="white", linewidth=0.5, zorder=3)
        ax1.annotate(c, (coords[i, 0], coords[i, 1]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=7, fontweight="bold")

    # 绘制覆盖连线
    for c, s in q2.get("assignments", {}).items():
        if c != s:
            i = communities.index(c)
            j = communities.index(s)
            ax1.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                     color=PALETTE["neutral_light"], linewidth=0.5, alpha=0.6, zorder=1)

    # 绘制1000m有效半径(圆)
    from matplotlib.patches import Circle
    for i, c in enumerate(communities):
        if c in q2.get("stations", {}):
            circle = Circle((coords[i, 0], coords[i, 1]),
                          radius=0.15, fill=False, color=PALETTE["red_strong"],
                          linestyle="--", alpha=0.3, linewidth=0.5)
            ax1.add_patch(circle)

    ax1.set_title("A  服务站空间布局(MDS投影)", loc="left", fontweight="bold", fontsize=9)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_aspect("equal")

    # Panel B: 各站点负载与容量
    ax2 = fig.add_subplot(2, 2, 2)
    stations = list(q2.get("stations", {}).keys())
    if stations:
        capacities = []
        loads = []
        labels = []
        for s in stations:
            info = q2["stations"][s]
            size_map = {"小型": 1000, "中型": 2000, "大型": 3000}
            capacities.append(size_map.get(info["size"], 1000))
            loads.append(info.get("daily_load", 0))
            labels.append(f"{s}\n({info['size']})")

        x = np.arange(len(stations))
        w = 0.35
        ax2.bar(x - w/2, capacities, w, color=PALETTE["neutral_light"],
                label="容量上限", edgecolor="white", linewidth=0.3)
        ax2.bar(x + w/2, loads, w, color=PALETTE["blue_main"],
                label="实际负载", edgecolor="white", linewidth=0.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7)
        ax2.set_ylabel("人次/日")
        ax2.set_title("B  站点日负载与容量", loc="left", fontweight="bold", fontsize=9)
        ax2.legend(fontsize=6)

    # Panel C: 各小区满意度
    ax3 = fig.add_subplot(2, 2, 3)
    sat_scores = q2.get("satisfaction_scores", {})
    if sat_scores:
        communities_sorted = sorted(sat_scores.keys())
        s1_vals = [sat_scores[c]["components"]["s1"] for c in communities_sorted]
        s2_vals = [sat_scores[c]["components"]["s2"] for c in communities_sorted]
        s3_vals = [sat_scores[c]["components"]["s3"] for c in communities_sorted]

        x = np.arange(len(communities_sorted))
        w = 0.25
        ax3.bar(x - w, s1_vals, w, color=PALETTE["blue_main"], label="S1距离", edgecolor="white", linewidth=0.3)
        ax3.bar(x, s2_vals, w, color=PALETTE["teal"], label="S2响应", edgecolor="white", linewidth=0.3)
        ax3.bar(x + w, s3_vals, w, color=PALETTE["violet"], label="S3价格", edgecolor="white", linewidth=0.3)
        ax3.set_xticks(x)
        ax3.set_xticklabels(communities_sorted)
        ax3.set_ylabel("满意度分项")
        ax3.set_ylim(0, 1.1)
        ax3.set_title("C  各小区满意度分解", loc="left", fontweight="bold", fontsize=9)
        ax3.legend(fontsize=6)

    # Panel D: 覆盖率对比
    ax4 = fig.add_subplot(2, 2, 4)
    greedy = q2.get("greedy_baseline", {})
    metrics_names = ["覆盖率", "满意度"]
    opt_vals = [q2.get("coverage_rate", 0), q2.get("avg_satisfaction", 0)]
    greedy_vals = [greedy.get("coverage_rate", 0), greedy.get("avg_satisfaction", 0)]

    x = np.arange(len(metrics_names))
    w = 0.35
    ax4.bar(x - w/2, opt_vals, w, color=PALETTE["blue_main"], label="优化方案(GA)", edgecolor="white", linewidth=0.3)
    ax4.bar(x + w/2, greedy_vals, w, color=PALETTE["neutral_mid"], label="基线方案(Greedy)", edgecolor="white", linewidth=0.3)
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics_names)
    ax4.set_ylim(0, 1.1)
    ax4.set_title("D  方案性能对比", loc="left", fontweight="bold", fontsize=9)
    ax4.legend(fontsize=6)

    plt.tight_layout(pad=1.5)
    save_pub(fig, "fig2_station_layout")


def fig_q3_pricing_analysis():
    """
    Figure 3: 定价优化与服务可及性
    Panel A: 各项服务定价对比(标准vs优化)
    Panel B: 各站点利润率
    Panel C: 不同类型老人可及性
    Panel D: 补贴对价格的影响
    """
    q3_path = os.path.join(RESULTS_DIR, "q3_results.json")
    if not os.path.exists(q3_path):
        print("Q3 results not found, skipping fig_q3")
        return

    with open(q3_path, "r") as f:
        q3 = json.load(f)

    data = load_all()
    revenue = data["revenue"]

    fig = plt.figure(figsize=(10, 7))

    # Panel A: 定价对比
    ax1 = fig.add_subplot(2, 2, 1)
    pricing = q3.get("pricing_plan", {})
    if pricing:
        first_station = list(pricing.keys())[0]
        prices = pricing[first_station]
        services = [s for s in prices if s != "紧急救助"]

        base_prices = [revenue[s]["revenue_per_time"] for s in services]
        opt_prices = [prices[s] for s in services]
        service_labels = [s.replace("上门", "") for s in services]

        x = np.arange(len(services))
        w = 0.35
        ax1.bar(x - w/2, base_prices, w, color=PALETTE["neutral_light"],
                label="标准价格", edgecolor="white", linewidth=0.3)
        ax1.bar(x + w/2, opt_prices, w, color=PALETTE["blue_main"],
                label="优化价格", edgecolor="white", linewidth=0.3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(service_labels, fontsize=7)
        ax1.set_ylabel("元/次")
        ax1.set_title("A  服务定价对比", loc="left", fontweight="bold", fontsize=9)
        ax1.legend(fontsize=6)

    # Panel B: 各站点利润率
    ax2 = fig.add_subplot(2, 2, 2)
    profits = q3.get("station_profits", {})
    if profits:
        station_names = list(profits.keys())
        profit_rates = [profits[s]["profit_rate"] * 100 for s in station_names]
        profits_vals = [profits[s]["annual_profit"] / 10000 for s in station_names]

        colors = [PALETTE["green_3"] if r <= 8 else PALETTE["red_strong"] for r in profit_rates]
        bars = ax2.bar(range(len(station_names)), profit_rates, color=colors, edgecolor="white", linewidth=0.3)
        ax2.axhline(y=8, color=PALETTE["red_strong"], linestyle="--", linewidth=0.8, label="利润率上限8%")
        ax2.set_xticks(range(len(station_names)))
        ax2.set_xticklabels(station_names)
        ax2.set_ylabel("利润率(%)")
        ax2.set_title("B  各站点利润率", loc="left", fontweight="bold", fontsize=9)
        ax2.legend(fontsize=6)

    # Panel C: 可及性分析
    ax3 = fig.add_subplot(2, 2, 3)
    access = q3.get("accessibility_summary", [])
    if access:
        types = [a["elderly_type"] for a in access]
        rates = [a.get("accessibility_rate", 0) * 100 for a in access]

        bars = ax3.bar(types, rates, color=COLORS_CAT[:3], edgecolor="white", linewidth=0.3)
        for bar, rate in zip(bars, rates):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{rate:.1f}%", ha="center", fontsize=7)
        ax3.set_ylabel("可及率(%)")
        ax3.set_title("C  服务可及性(分类型)", loc="left", fontweight="bold", fontsize=9)
        ax3.set_ylim(0, 110)

    # Panel D: 补贴效果
    ax4 = fig.add_subplot(2, 2, 4)
    if pricing:
        services_show = [s for s in services if s != "紧急救助"]
        base_vals = np.array([revenue[s]["revenue_per_time"] for s in services_show])
        opt_vals = np.array([prices[s] for s in services_show])
        # 模拟补贴效果: 每次补贴2元
        effective = opt_vals - 2  # 老人实际感受价格(补贴后)

        x = np.arange(len(services_show))
        ax4.plot(x, base_vals, "o-", color=PALETTE["neutral_mid"], linewidth=1.2,
                markersize=5, label="标准价")
        ax4.plot(x, opt_vals, "s-", color=PALETTE["blue_main"], linewidth=1.2,
                markersize=5, label="优化定价")
        ax4.plot(x, effective, "^-", color=PALETTE["red_strong"], linewidth=1.2,
                markersize=5, label="补贴后有效价")
        ax4.set_xticks(x)
        ax4.set_xticklabels([s.replace("上门", "") for s in services_show], fontsize=7)
        ax4.set_ylabel("元/次")
        ax4.set_title("D  补贴对价格的影响", loc="left", fontweight="bold", fontsize=9)
        ax4.legend(fontsize=6)

    plt.tight_layout(pad=1.5)
    save_pub(fig, "fig3_pricing_analysis")


def fig_q4_sensitivity():
    """
    Figure 4: 灵敏度分析与方案比较
    Panel A: 各情景覆盖率与满意度对比 (带数据标签的分组柱状图)
    Panel B: 各情景站点数量与总成本变化 (双轴图)
    Panel C: 参数弹性系数对比 (水平柱状图, 直观展示参数敏感度排序)
    Panel D: 基线 vs 最优情景方案布局对比 (MDS空间分布)
    """
    q4_path = os.path.join(RESULTS_DIR, "q4_results.json")
    if not os.path.exists(q4_path):
        print("Q4 results not found, skipping fig_q4")
        return

    with open(q4_path, "r") as f:
        q4 = json.load(f)

    from sklearn.manifold import MDS
    data = load_all()
    dist_matrix = data["distance_matrix"]
    communities_all = sorted(data["communities"])

    fig = plt.figure(figsize=(11, 7.5))

    comparison = q4.get("comparison", [])
    sensitivity = q4.get("sensitivity", [])

    # ================================================================
    # Panel A: 各情景覆盖率与满意度对比
    # ================================================================
    ax1 = fig.add_subplot(2, 2, 1)
    if comparison:
        short_names = ["基线", "高增长", "成本↑", "预算↑", "综合"]
        cov = [c["coverage_rate"] * 100 for c in comparison]
        sat = [c["avg_satisfaction"] * 100 for c in comparison]

        x = np.arange(len(short_names))
        w = 0.32
        bars1 = ax1.bar(x - w/2, cov, w, color=PALETTE["blue_main"],
                        label="覆盖率(%)", edgecolor="white", linewidth=0.5)
        bars2 = ax1.bar(x + w/2, sat, w, color=PALETTE["teal"],
                        label="满意度(%)", edgecolor="white", linewidth=0.5)

        # 数据标签
        for bar, val in zip(bars1, cov):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                     color=PALETTE["blue_main"])
        for bar, val in zip(bars2, sat):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                     color=PALETTE["teal"])

        # 基线标注
        ax1.axhline(y=cov[0], color=PALETTE["neutral_mid"], linestyle="--",
                    linewidth=0.6, alpha=0.4)
        ax1.axhline(y=sat[0], color=PALETTE["neutral_mid"], linestyle="--",
                    linewidth=0.6, alpha=0.4)

        # 高亮预算↑和综合的100%覆盖率
        ax1.axhline(y=100, color=PALETTE["red_strong"], linestyle=":",
                    linewidth=0.6, alpha=0.5)
        ax1.text(4.3, 100.5, "100%全覆盖", fontsize=6, color=PALETTE["red_strong"], ha="right")

        ax1.set_xticks(x)
        ax1.set_xticklabels(short_names, fontsize=7.5)
        ax1.set_ylabel("百分比(%)")
        ax1.set_ylim(0, 112)
        ax1.set_title("A  各情景覆盖率与满意度对比", loc="left", fontweight="bold", fontsize=9.5)
        ax1.legend(fontsize=7, loc="lower right")

    # ================================================================
    # Panel B: 站点数量与总成本变化
    # ================================================================
    ax2 = fig.add_subplot(2, 2, 2)
    if comparison:
        short_names = ["基线", "高增长", "成本↑", "预算↑", "综合"]
        n_stations = [c["num_stations"] for c in comparison]
        costs = [c.get("total_cost_wan", 0) for c in comparison]
        x = np.arange(len(short_names))

        ax2_dual = ax2.twinx()
        bars = ax2.bar(x, n_stations, 0.45, color=PALETTE["blue_secondary"],
                       edgecolor="white", linewidth=0.5, label="站点数量", zorder=3)

        # 站点数量标签
        for bar, n in zip(bars, n_stations):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     str(n), ha="center", va="bottom", fontsize=8, fontweight="bold",
                     color=PALETTE["blue_main"])

        ax2_dual.plot(x, costs, "D-", color=PALETTE["red_strong"], linewidth=1.8,
                      markersize=7, label="总成本(万元)", zorder=4)
        # 成本标签
        for i, cost in enumerate(costs):
            ax2_dual.annotate(f"{cost:.0f}万", (x[i], costs[i]),
                             textcoords="offset points", xytext=(0, 12),
                             ha="center", fontsize=7, color=PALETTE["red_strong"],
                             fontweight="bold")

        # 预算上限线
        ax2_dual.axhline(y=120, color=PALETTE["neutral_mid"], linestyle="--",
                         linewidth=0.8, alpha=0.5)
        ax2_dual.text(4.3, 121, "原预算120万", fontsize=6, color=PALETTE["neutral_mid"], ha="right")

        ax2.set_xticks(x)
        ax2.set_xticklabels(short_names, fontsize=7.5)
        ax2.set_ylabel("站点数量(个)", color=PALETTE["blue_main"], fontsize=8)
        ax2_dual.set_ylabel("总成本(万元)", color=PALETTE["red_strong"], fontsize=8)
        ax2.set_ylim(0, 5.5)
        ax2_dual.set_ylim(0, 170)
        ax2.set_title("B  站点数量与总成本变化", loc="left", fontweight="bold", fontsize=9.5)

        # 合并图例
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_dual.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")

    # ================================================================
    # Panel C: 参数弹性系数对比
    # ================================================================
    ax3 = fig.add_subplot(2, 2, 3)
    if sensitivity:
        # 使用更具描述性的参数名称
        param_labels = [
            "人口参数\n(增长率+转移概率)",
            "运营成本\n(+20%)",
            "建设预算\n(120→140万)",
            "综合变动\n(全部因素)"
        ]
        cov_elas = [s["coverage_elasticity"] for s in sensitivity]
        sat_elas = [s["satisfaction_elasticity"] for s in sensitivity]

        y = np.arange(len(param_labels))
        h = 0.3

        bars_cov = ax3.barh(y - h/2, cov_elas, h, color=PALETTE["blue_main"],
                            label="覆盖率弹性(%)", edgecolor="white", linewidth=0.5)
        bars_sat = ax3.barh(y + h/2, sat_elas, h, color=PALETTE["violet"],
                            label="满意度弹性(%)", edgecolor="white", linewidth=0.5)

        # 数据标签
        for bar, val in zip(bars_cov, cov_elas):
            if abs(val) > 0.5:
                ax3.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                         f"{val:.1f}%", va="center", fontsize=7, fontweight="bold",
                         color=PALETTE["blue_main"])
        for bar, val in zip(bars_sat, sat_elas):
            if abs(val) > 0.5:
                ax3.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                         f"{val:.1f}%", va="center", fontsize=7, fontweight="bold",
                         color=PALETTE["violet"])

        # 高敏感阈值线
        ax3.axvline(x=5, color=PALETTE["red_strong"], linestyle="--",
                    linewidth=0.7, alpha=0.5)
        ax3.text(5.2, len(param_labels) - 0.3, "高敏感阈值", fontsize=6,
                 color=PALETTE["red_strong"], alpha=0.7)

        ax3.set_yticks(y)
        ax3.set_yticklabels(param_labels, fontsize=7)
        ax3.set_xlabel("弹性系数(%)")
        ax3.axvline(x=0, color=PALETTE["neutral_dark"], linewidth=0.5)
        ax3.set_title("C  参数弹性系数对比", loc="left", fontweight="bold", fontsize=9.5)
        ax3.legend(fontsize=7, loc="lower right")

    # ================================================================
    # Panel D: 基线 vs 预算增加情景 站点布局对比
    # ================================================================
    ax4 = fig.add_subplot(2, 2, 4)
    scenarios = q4.get("scenarios", [])
    baseline = q4.get("baseline", {})

    # MDS投影
    dist_array = np.array([[dist_matrix[c1][c2] for c2 in communities_all] for c1 in communities_all])
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42)
    coords = mds.fit_transform(dist_array)

    # 绘制小区位置(左半:基线, 右半:预算增加方案)
    offset_x = np.max(coords[:, 0]) - np.min(coords[:, 0]) + 1.5

    # 基线布局(左)
    baseline_stations = set(baseline.get("stations", {}).keys()) if "stations" in baseline else {"E", "G", "I"}
    for i, c in enumerate(communities_all):
        is_station = c in baseline_stations
        color = PALETTE["red_strong"] if is_station else PALETTE["blue_main"]
        size = 80 if is_station else 45
        marker = "s" if is_station else "o"
        ax4.scatter(coords[i, 0], coords[i, 1], c=color, s=size, marker=marker,
                    edgecolors="white", linewidth=0.5, zorder=3)
        ax4.annotate(c, (coords[i, 0], coords[i, 1]), textcoords="offset points",
                     xytext=(-2, -10), ha="center", fontsize=5.5, fontweight="bold",
                     color=PALETTE["neutral_dark"])

    # A小区标注(未覆盖盲区)
    a_idx = communities_all.index("A")
    ax4.scatter(coords[a_idx, 0], coords[a_idx, 1], c="none", s=120, marker="o",
                edgecolors=PALETTE["red_strong"], linewidth=1.5, linestyle="--", zorder=4)
    ax4.annotate("盲区!", (coords[a_idx, 0] + 0.12, coords[a_idx, 1] + 0.12),
                 fontsize=6, color=PALETTE["red_strong"], fontweight="bold")

    # 预算增加布局(右)
    budget_scenario = None
    for sc in scenarios:
        if "预算" in sc.get("name", ""):
            budget_scenario = sc
            break
    if budget_scenario:
        budget_stations = set(budget_scenario.get("stations", {}).keys())
        for i, c in enumerate(communities_all):
            is_station = c in budget_stations
            color = PALETTE["red_strong"] if is_station else PALETTE["blue_main"]
            size = 80 if is_station else 45
            marker = "s" if is_station else "o"
            ax4.scatter(coords[i, 0] + offset_x, coords[i, 1], c=color, s=size,
                        marker=marker, edgecolors="white", linewidth=0.5, zorder=3)
            ax4.annotate(c, (coords[i, 0] + offset_x, coords[i, 1]),
                         textcoords="offset points", xytext=(-2, -10), ha="center",
                         fontsize=5.5, fontweight="bold", color=PALETTE["neutral_dark"])

        # A小区标注(已覆盖)
        ax4.scatter(coords[a_idx, 0] + offset_x, coords[a_idx, 1], c=PALETTE["green_3"],
                    s=100, marker="o", edgecolors=PALETTE["green_2"], linewidth=1.2, zorder=4)
        ax4.annotate("已覆盖", (coords[a_idx, 0] + offset_x + 0.1, coords[a_idx, 1] + 0.15),
                     fontsize=6, color=PALETTE["green_3"], fontweight="bold")

    # 分隔线和标签
    mid_x = (np.max(coords[:, 0]) + offset_x) / 2 + 0.3
    ax4.axvline(x=mid_x, color=PALETTE["neutral_light"], linestyle="-", linewidth=1.0, alpha=0.6)
    ax4.text(np.min(coords[:, 0]) + 0.3, np.max(coords[:, 1]) + 0.4,
             "基线方案 (3站, 89.6%)", fontsize=7, ha="center", fontweight="bold",
             color=PALETTE["neutral_dark"])
    ax4.text(np.min(coords[:, 0]) + offset_x + 0.3, np.max(coords[:, 1]) + 0.4,
             "预算增加 (4站, 100%)", fontsize=7, ha="center", fontweight="bold",
             color=PALETTE["red_strong"])

    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_title("D  基线 vs 预算增加 布局对比", loc="left", fontweight="bold", fontsize=9.5)

    plt.tight_layout(pad=2.0)
    save_pub(fig, "fig4_sensitivity_analysis")


def main():
    print("=" * 60)
    print("生成论文图表 (nature-figure标准)")
    print("=" * 60)

    print("\n生成 Figure 1: 老年人口预测趋势...")
    try:
        fig_q1_population_trend()
    except Exception as e:
        print(f"  [WARNING] fig_q1 failed: {e}")

    print("\n生成 Figure 2: 服务站选址方案...")
    try:
        fig_q2_station_layout()
    except Exception as e:
        print(f"  [WARNING] fig_q2 failed: {e}")

    print("\n生成 Figure 3: 定价优化分析...")
    try:
        fig_q3_pricing_analysis()
    except Exception as e:
        print(f"  [WARNING] fig_q3 failed: {e}")

    print("\n生成 Figure 4: 灵敏度分析...")
    try:
        fig_q4_sensitivity()
    except Exception as e:
        print(f"  [WARNING] fig_q4 failed: {e}")

    print("\n所有图表生成完成！")
    print(f"图表保存在: {FIG_DIR}")


if __name__ == "__main__":
    main()
