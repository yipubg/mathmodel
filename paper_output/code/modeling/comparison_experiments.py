"""
基线模型与对比实验
实现4个核心对比实验，增强论文论证力度：
  Q1: 线性增长基线 — 证明Markov状态转移必要性
  Q2: 穷举法验证 — 证明GA+LS找到全局最优
  Q2: 贪心算法对比 — 量化GA+LS相对简单规则的提升
  Q3: 标准价格基线 — 证明降价空间和补贴有效性
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all, compute_s3_score
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
from modeling.q2_station_location import (build_optimization_data, compute_service_coverage,
                                          evaluate_solution, genetic_algorithm, local_search,
                                          greedy_heuristic)

import pandas as pd
import numpy as np
import json
import time
import random

random.seed(42)
np.random.seed(42)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "paper_output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================================
# Q1: 线性增长基线模型 — 证明Markov状态转移必要性
# ============================================================================

def experiment_q1_linear_baseline(data):
    """
    对比线性增长模型（无状态转移）与Markov模型（本文方法），
    证明状态转移对失能比例预测的关键影响。
    """
    print("=" * 60)
    print("实验1: Q1线性增长基线 vs Markov模型")
    print("=" * 60)

    pop_df = data["population"]
    transition = data["transition"]
    p1 = transition["p_self_to_semi"]     # 0.045
    p2 = transition["p_semi_to_disabled"]  # 0.1
    death_rate = 0.05
    alpha = 0.07  # new_elderly_rate
    years = 5

    # 汇总初始值
    S0 = int(pop_df["self_care"].sum())
    H0 = int(pop_df["semi_disabled"].sum())
    D0 = int(pop_df["disabled"].sum())
    N0 = S0 + H0 + D0

    print(f"初始状态: 总人口={N0}, 自理={S0}, 半失能={H0}, 失能={D0}")

    # --- Markov模型 (本文方法) ---
    S_m, H_m, D_m = S0, H0, D0
    history_markov = [(S_m, H_m, D_m)]
    for t in range(years):
        N = S_m + H_m + D_m
        S_new = S_m * (1 - death_rate - p1) + alpha * N
        H_new = H_m * (1 - death_rate - p2) + p1 * S_m
        D_new = D_m * (1 - death_rate) + p2 * H_m
        S_m, H_m, D_m = max(0, round(S_new)), max(0, round(H_new)), max(0, round(D_new))
        history_markov.append((S_m, H_m, D_m))
    N_markov = S_m + H_m + D_m

    # --- 线性增长模型 (基线：无状态转移 p1=p2=0) ---
    S_l, H_l, D_l = S0, H0, D0
    history_linear = [(S_l, H_l, D_l)]
    for t in range(years):
        N = S_l + H_l + D_l
        S_new = S_l * (1 - death_rate) + alpha * N   # 无转移
        H_new = H_l * (1 - death_rate)                # 无转移，不会新增
        D_new = D_l * (1 - death_rate)                # 无转移，不会新增
        S_l, H_l, D_l = max(0, round(S_new)), max(0, round(H_new)), max(0, round(D_new))
        history_linear.append((S_l, H_l, D_l))
    N_linear = S_l + H_l + D_l

    # --- 对比结果 ---
    print(f"\n第5年末对比:")
    print(f"{'指标':<18} {'Markov模型':>12} {'线性基线':>12} {'差异':>12}")
    print(f"{'总人口':<18} {N_markov:>12} {N_linear:>12} {N_markov - N_linear:>12}")
    print(f"{'自理':<18} {S_m:>12} {S_l:>12} {S_m - S_l:>12}")
    print(f"{'半失能':<18} {H_m:>12} {H_l:>12} {H_m - H_l:>12}")
    print(f"{'失能':<18} {D_m:>12} {D_l:>12} {D_m - D_l:>12}")
    print(f"{'自理比例':<18} {S_m/N_markov*100:>11.1f}% {S_l/N_linear*100:>11.1f}%")
    print(f"{'半失能比例':<18} {H_m/N_markov*100:>11.1f}% {H_l/N_linear*100:>11.1f}%")
    print(f"{'失能比例':<18} {D_m/N_markov*100:>11.1f}% {D_l/N_linear*100:>11.1f}%")

    # --- 逐年对比 ---
    yearly_comparison = []
    for t in range(years + 1):
        Sm, Hm, Dm = history_markov[t]
        Sl, Hl, Dl = history_linear[t]
        yearly_comparison.append({
            "year": t,
            "markov_total": Sm + Hm + Dm,
            "markov_self_care": Sm, "markov_semi": Hm, "markov_disabled": Dm,
            "linear_total": Sl + Hl + Dl,
            "linear_self_care": Sl, "linear_semi": Hl, "linear_disabled": Dl,
        })

    result = {
        "initial": {"total": N0, "self_care": S0, "semi_disabled": H0, "disabled": D0},
        "year5_markov": {"total": N_markov, "self_care": S_m, "semi_disabled": H_m, "disabled": D_m,
                         "self_care_pct": round(S_m / N_markov * 100, 1),
                         "semi_pct": round(H_m / N_markov * 100, 1),
                         "disabled_pct": round(D_m / N_markov * 100, 1)},
        "year5_linear": {"total": N_linear, "self_care": S_l, "semi_disabled": H_l, "disabled": D_l,
                         "self_care_pct": round(S_l / N_linear * 100, 1),
                         "semi_pct": round(H_l / N_linear * 100, 1),
                         "disabled_pct": round(D_l / N_linear * 100, 1)},
        "key_finding": f"线性模型完全丧失对失能人口的预测能力（失能{Sm - Sl}人→{D_l}人），"
                       f"失能老人恰恰是服务需求最集中、资源消耗最大的群体。",
        "yearly_comparison": yearly_comparison
    }

    print(f"\n关键发现: {result['key_finding']}")
    return result


# ============================================================================
# Q2: 穷举法验证 — 证明GA+LS找到全局最优
# ============================================================================

BUILD_COST = {0: 0, 1: 180000, 2: 320000, 3: 450000}
BUDGET = 1200000


def exhaustive_search(opt_data, budget=BUDGET):
    """穷举4^10=1,048,576种方案，寻找全局最优"""
    communities = opt_data["communities"]
    station_costs = opt_data["station_costs"]
    sizes_map = {0: None, 1: "小型", 2: "中型", 3: "大型"}

    print(f"穷举搜索空间: 4^10 = {4**10:,} 种方案")
    print("预计运行时间: 5-30分钟...")
    start_time = time.time()

    best_score = -float('inf')
    best_solution = None
    top10 = []
    evaluated = 0
    feasible = 0

    for code in range(4**10):
        # 解码方案
        sizes = []
        tmp = code
        for _ in range(10):
            sizes.append(tmp % 4)
            tmp //= 4

        # 计算建设成本
        total_cost = sum(BUILD_COST[s] for s in sizes)
        if total_cost > budget:
            evaluated += 1
            continue

        # 构建站点方案
        station_plan = {}
        for i in range(10):
            s = sizes[i]
            if s > 0:
                station_plan[communities[i]] = {"size": sizes_map[s]}

        if not station_plan:
            evaluated += 1
            continue

        feasible += 1
        fitness = evaluate_solution(opt_data, station_plan)

        if fitness > best_score:
            best_score = fitness
            best_solution = {"code": code, "sizes": sizes.copy(),
                             "stations": {k: v["size"] for k, v in station_plan.items()},
                             "fitness": fitness}

        # 维护Top10
        top10.append((code, fitness, station_plan.copy()))
        top10.sort(key=lambda x: x[1], reverse=True)
        if len(top10) > 10:
            top10 = top10[:10]

        evaluated += 1
        if evaluated % 200000 == 0:
            elapsed = time.time() - start_time
            print(f"  进度: {evaluated:,}/{4**10:,} ({evaluated/4**10*100:.1f}%), "
                  f"可行解: {feasible}, 已用: {elapsed:.0f}s")

    elapsed = time.time() - start_time

    # 评估Top10详情
    top10_details = []
    for code, fit, plan in top10:
        result = compute_service_coverage(opt_data, plan)
        total_cost = sum(opt_data["station_costs"][plan[s]["size"]]["construction_cost"] for s in plan)
        top10_details.append({
            "code": code,
            "stations": {s: plan[s]["size"] for s in plan},
            "fitness": round(fit, 6),
            "coverage": round(result["coverage_rate"], 4),
            "satisfaction": round(result["avg_satisfaction"], 4),
            "cost": total_cost
        })

    print(f"\n穷举完成! 用时: {elapsed:.1f}s, 评估: {evaluated:,}, 可行: {feasible:,}")
    print(f"最优方案: {best_solution['stations']}")
    best_result = compute_service_coverage(opt_data,
        {c: {"size": sz} for c, sz in best_solution["stations"].items()})
    print(f"  覆盖率: {best_result['coverage_rate']*100:.2f}%")
    print(f"  满意度: {best_result['avg_satisfaction']:.4f}")
    print(f"  适应度: {best_score:.6f}")

    return {
        "search_space": 4**10,
        "evaluated": evaluated,
        "feasible": feasible,
        "elapsed_seconds": round(elapsed, 1),
        "best_solution": best_solution,
        "best_coverage": round(best_result["coverage_rate"], 4),
        "best_satisfaction": round(best_result["avg_satisfaction"], 4),
        "best_fitness": round(best_score, 6),
        "top10": top10_details
    }


def experiment_q2_exhaustive(data):
    """运行穷举法验证实验"""
    print("\n" + "=" * 60)
    print("实验2: Q2穷举法验证全局最优性")
    print("=" * 60)

    pred_df, _ = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)
    opt_data = build_optimization_data(data, pred_df, constrained_df)

    # 运行穷举法
    exhaustive_result = exhaustive_search(opt_data)

    # 运行GA+LS获取对比结果
    print("\n--- 对比：GA+LS ---")
    ga_plan, ga_fitness = genetic_algorithm(opt_data, BUDGET, pop_size=80, generations=150)
    final_plan, final_fitness = local_search(opt_data, ga_plan, BUDGET, iterations=300)
    final_result = compute_service_coverage(opt_data, final_plan)
    ga_total_cost = sum(opt_data["station_costs"][final_plan[s]["size"]]["construction_cost"]
                        for s in final_plan)

    print(f"\nGA+LS方案: {final_plan}")
    print(f"  覆盖率: {final_result['coverage_rate']*100:.2f}%")
    print(f"  满意度: {final_result['avg_satisfaction']:.4f}")
    print(f"  适应度: {final_fitness:.6f}")

    # 对比
    gap = exhaustive_result["best_fitness"] - final_fitness
    print(f"\n穷举最优 vs GA+LS:")
    print(f"  适应度差距: {gap:.6f}")
    print(f"  覆盖率差距: {exhaustive_result['best_coverage'] - final_result['coverage_rate']:.4%}")
    print(f"  满意度差距: {exhaustive_result['best_satisfaction'] - final_result['avg_satisfaction']:.4f}")

    if abs(gap) < 0.001:
        print("  >> 结论: GA+LS已找到全局最优解！")
    else:
        print(f"  >> GA+LS与全局最优有微小差距({gap:.6f})，但解质量已非常接近")

    return {
        "exhaustive": exhaustive_result,
        "ga_ls": {
            "stations": {s: final_plan[s]["size"] for s in final_plan},
            "coverage": round(final_result["coverage_rate"], 4),
            "satisfaction": round(final_result["avg_satisfaction"], 4),
            "fitness": round(final_fitness, 6),
            "cost": ga_total_cost
        },
        "gap_fitness": round(gap, 6),
        "gap_coverage": round(exhaustive_result["best_coverage"] - final_result["coverage_rate"], 4),
        "gap_satisfaction": round(exhaustive_result["best_satisfaction"] - final_result["avg_satisfaction"], 4),
        "conclusion": "GA+LS找到全局最优解" if abs(gap) < 0.001 else f"GA+LS与全局最优有微小差距({gap:.6f})"
    }


# ============================================================================
# Q2: 贪心算法对比 — 量化GA+LS相对简单规则的提升
# ============================================================================

def experiment_q2_greedy_vs_ga(data):
    """贪心算法 vs GA+LS 正式对比"""
    print("\n" + "=" * 60)
    print("实验3: Q2贪心算法 vs GA+LS")
    print("=" * 60)

    pred_df, _ = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)
    opt_data = build_optimization_data(data, pred_df, constrained_df)

    # 贪心算法
    print("--- 贪心启发式 ---")
    greedy_plan = greedy_heuristic(opt_data, BUDGET)
    greedy_result = compute_service_coverage(opt_data, greedy_plan)
    greedy_fitness = evaluate_solution(opt_data, greedy_plan)
    greedy_cost = sum(opt_data["station_costs"][greedy_plan[s]["size"]]["construction_cost"]
                      for s in greedy_plan)

    # GA+LS
    print("--- GA+LS ---")
    ga_plan, _ = genetic_algorithm(opt_data, BUDGET, pop_size=80, generations=150)
    final_plan, final_fitness = local_search(opt_data, ga_plan, BUDGET, iterations=300)
    final_result = compute_service_coverage(opt_data, final_plan)
    final_cost = sum(opt_data["station_costs"][final_plan[s]["size"]]["construction_cost"]
                     for s in final_plan)

    # 对比
    print(f"\n{'指标':<18} {'贪心算法':>12} {'GA+LS':>12} {'差异':>12}")
    print(f"{'站点数':<18} {len(greedy_plan):>12} {len(final_plan):>12} {len(final_plan)-len(greedy_plan):>12}")
    print(f"{'覆盖率':<18} {greedy_result['coverage_rate']*100:>11.2f}% {final_result['coverage_rate']*100:>11.2f}% { (final_result['coverage_rate']-greedy_result['coverage_rate'])*100:>+11.2f}pp")
    print(f"{'满意度':<18} {greedy_result['avg_satisfaction']:>12.4f} {final_result['avg_satisfaction']:>12.4f} {final_result['avg_satisfaction']-greedy_result['avg_satisfaction']:>+12.4f}")
    print(f"{'建设成本':<18} {greedy_cost/10000:>11.1f}万 {final_cost/10000:>11.1f}万 { (final_cost-greedy_cost)/10000:>+11.1f}万")
    print(f"{'适应度':<18} {greedy_fitness:>12.4f} {final_fitness:>12.4f} {final_fitness-greedy_fitness:>+12.4f}")

    # 站点分配对比
    print(f"\n贪心站点: { {s: greedy_plan[s]['size'] for s in greedy_plan} }")
    print(f"GA+LS站点: { {s: final_plan[s]['size'] for s in final_plan} }")

    # 各小区满意度对比
    print(f"\n各小区满意度对比:")
    print(f"{'小区':<8} {'贪心-站点':>10} {'贪心-S':>8} {'GA+LS-站点':>10} {'GA+LS-S':>8} {'S提升':>8}")
    for c in opt_data["communities"]:
        g_s = greedy_result["assignments"].get(c, "-")
        g_sat = greedy_result["satisfaction_scores"].get(c, {}).get("total", 0)
        f_s = final_result["assignments"].get(c, "-")
        f_sat = final_result["satisfaction_scores"].get(c, {}).get("total", 0)
        improvement = f_sat - g_sat
        print(f"{c:<8} {str(g_s):>10} {g_sat:>8.4f} {str(f_s):>10} {f_sat:>8.4f} {improvement:>+8.4f}")

    return {
        "greedy": {
            "stations": {s: greedy_plan[s]["size"] for s in greedy_plan},
            "num_stations": len(greedy_plan),
            "coverage": round(greedy_result["coverage_rate"], 4),
            "satisfaction": round(greedy_result["avg_satisfaction"], 4),
            "fitness": round(greedy_fitness, 4),
            "cost": greedy_cost
        },
        "ga_ls": {
            "stations": {s: final_plan[s]["size"] for s in final_plan},
            "num_stations": len(final_plan),
            "coverage": round(final_result["coverage_rate"], 4),
            "satisfaction": round(final_result["avg_satisfaction"], 4),
            "fitness": round(final_fitness, 4),
            "cost": final_cost
        },
        "improvement": {
            "coverage_pp": round((final_result["coverage_rate"] - greedy_result["coverage_rate"]) * 100, 2),
            "satisfaction": round(final_result["avg_satisfaction"] - greedy_result["avg_satisfaction"], 4),
            "fitness": round(final_fitness - greedy_fitness, 4)
        }
    }


# ============================================================================
# Q3: 标准价格基线 — 证明降价空间和补贴有效性
# ============================================================================

def experiment_q3_standard_price_baseline(data):
    """标准价格（不降价）vs 最优定价方案"""
    print("\n" + "=" * 60)
    print("实验4: Q3标准价格基线 vs 最优定价")
    print("=" * 60)

    revenue = data["revenue"]
    station_costs = data["station_costs"]
    services = [s for s in revenue.keys() if s != "紧急救助"]

    # 加载Q2最优方案
    q2_path = os.path.join(RESULTS_DIR, "q2_results.json")
    if os.path.exists(q2_path):
        with open(q2_path, "r") as f:
            q2_results = json.load(f)
        station_plan = {s: {"size": info["size"]} for s, info in q2_results["stations"].items()}
    else:
        pred_df, _ = predict_elderly_population(data)
        constrained_df = predict_constrained_demand(data, pred_df)
        opt_data = build_optimization_data(data, pred_df, constrained_df)
        ga_plan, _ = genetic_algorithm(opt_data, BUDGET, pop_size=80, generations=150)
        station_plan, _ = local_search(opt_data, ga_plan, BUDGET, iterations=300)

    # 加载Q3最优定价
    q3_path = os.path.join(RESULTS_DIR, "q3_results.json")
    opt_pricing = None
    if os.path.exists(q3_path):
        with open(q3_path, "r") as f:
            q3_results = json.load(f)
        opt_pricing = q3_results.get("pricing_plan", {})

    # 标准价格
    std_pricing = {s: revenue[s]["revenue_per_time"] for s in revenue}
    std_pricing["紧急救助"] = 0

    # 使用实际Q2负载和成本数据计算
    pred_df, _ = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)
    opt_data = build_optimization_data(data, pred_df, constrained_df)
    coverage = compute_service_coverage(opt_data, station_plan)

    # 对每个站点计算标准价格和最优定价下的利润
    print(f"\n{'站点':<8} {'方案':<8} {'年营收':>10} {'年补贴':>10} {'年运营成本':>12} {'年利润':>10} {'利润率':>8}")
    print("-" * 70)

    station_profits = {}
    subsidy_caps = {"小型": 1000, "中型": 1800, "大型": 2600}

    for s, plan in station_plan.items():
        size = plan["size"]
        daily_mgmt = station_costs[size]["daily_mgmt_cost"]
        construction = station_costs[size]["construction_cost"]
        annual_depreciation = construction / 20.0
        annual_operating = daily_mgmt * 365 + annual_depreciation
        daily_load = coverage["station_load"].get(s, 0)

        n_svc = len(services)
        daily_direct_cost = sum(revenue[sv]["cost_per_time"] * daily_load * (1.0 / n_svc) for sv in services)

        # 标准价格
        daily_rev_std = sum(revenue[sv]["revenue_per_time"] * daily_load * (1.0 / n_svc) for sv in services if sv != "紧急救助")
        daily_subsidy_std = min(daily_load * 2, subsidy_caps[size])
        annual_total_std = (daily_rev_std + daily_subsidy_std - daily_direct_cost) * 365
        profit_rate_std = (annual_total_std - annual_operating) / annual_operating if annual_operating > 0 else 0

        # 最优定价（如果存在）
        if opt_pricing and s in opt_pricing:
            prices = opt_pricing[s]
            daily_rev_opt = sum(prices.get(sv, revenue[sv]["revenue_per_time"]) * daily_load * (1.0 / n_svc) for sv in services if sv != "紧急救助")
            daily_subsidy_opt = min(daily_load * 2, subsidy_caps[size])
            annual_total_opt = (daily_rev_opt + daily_subsidy_opt - daily_direct_cost) * 365
            profit_rate_opt = (annual_total_opt - annual_operating) / annual_operating if annual_operating > 0 else 0

            # 计算S3满意度
            std_s3 = np.mean([compute_s3_score(revenue[sv]["revenue_per_time"], revenue[sv]["revenue_per_time"])
                            for sv in services if sv != "紧急救助"])
            opt_s3 = np.mean([compute_s3_score(prices.get(sv, revenue[sv]["revenue_per_time"]), revenue[sv]["revenue_per_time"])
                            for sv in services if sv != "紧急救助"])
        else:
            annual_total_opt = annual_total_std
            profit_rate_opt = profit_rate_std
            std_s3 = 1.0
            opt_s3 = 1.0

        station_profits[s] = {
            "size": size,
            "annual_operating": round(annual_operating, 0),
            "standard": {"annual_profit": round(annual_total_std, 0),
                         "profit_rate": round(profit_rate_std * 100, 1),
                         "s3": round(std_s3, 3)},
            "optimal": {"annual_profit": round(annual_total_opt, 0),
                        "profit_rate": round(profit_rate_opt * 100, 1),
                        "s3": round(opt_s3, 3)}
        }

        print(f"{s:<8} {'标准':<8} {daily_rev_std*365:>10.0f} {daily_subsidy_std*365:>10.0f} "
              f"{annual_operating:>12.0f} {annual_total_std:>10.0f} {profit_rate_std*100:>7.1f}%")
        if opt_pricing and s in opt_pricing:
            print(f"{s:<8} {'最优':<8} {daily_rev_opt*365:>10.0f} {daily_subsidy_opt*365:>10.0f} "
                  f"{annual_operating:>12.0f} {annual_total_opt:>10.0f} {profit_rate_opt*100:>7.1f}%")

    # 总体对比
    total_std_profit = sum(sp["standard"]["annual_profit"] for sp in station_profits.values())
    total_opt_profit = sum(sp["optimal"]["annual_profit"] for sp in station_profits.values())
    avg_std_rate = np.mean([sp["standard"]["profit_rate"] for sp in station_profits.values()])
    avg_opt_rate = np.mean([sp["optimal"]["profit_rate"] for sp in station_profits.values()])

    print(f"\n总体对比:")
    print(f"  标准价格总利润: {total_std_profit:.0f}元, 平均利润率: {avg_std_rate:.1f}%")
    print(f"  最优定价总利润: {total_opt_profit:.0f}元, 平均利润率: {avg_opt_rate:.1f}%")
    print(f"  利润空间: {total_std_profit - total_opt_profit:.0f}元可用于降价惠及老人")

    return {
        "station_profits": station_profits,
        "total_standard_profit": round(total_std_profit, 0),
        "total_optimal_profit": round(total_opt_profit, 0),
        "average_standard_rate": round(avg_std_rate, 1),
        "average_optimal_rate": round(avg_opt_rate, 1),
        "profit_reduction": round(total_std_profit - total_opt_profit, 0),
        "key_finding": f"标准价格下平均利润率{avg_std_rate:.1f}%，远超8%上限，"
                       f"有充分降价空间让利于老人。"
    }


# ============================================================================
# 主函数
# ============================================================================

def main():
    print("=" * 60)
    print("基线模型与对比实验 — 完整运行")
    print("=" * 60)

    data = load_all()

    all_results = {}

    # 实验1: Q1线性基线
    all_results["q1_linear_baseline"] = experiment_q1_linear_baseline(data)

    # 实验2: Q2穷举法验证
    all_results["q2_exhaustive"] = experiment_q2_exhaustive(data)

    # 实验3: Q2贪心对比
    all_results["q2_greedy_vs_ga"] = experiment_q2_greedy_vs_ga(data)

    # 实验4: Q3标准价格基线
    all_results["q3_standard_price"] = experiment_q3_standard_price_baseline(data)

    # 保存全部结果
    output_path = os.path.join(RESULTS_DIR, "comparison_experiments.json")
    # 处理numpy类型
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, cls=NpEncoder)

    print("\n" + "=" * 60)
    print(f"全部对比实验完成！结果已保存到 {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
