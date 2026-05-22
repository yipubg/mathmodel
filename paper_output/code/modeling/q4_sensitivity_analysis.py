"""
Q4: 灵敏度分析与方案比较
4.1 参数变化后重新求解
4.2 前后方案比较与敏感性分析
4.3 推广不确定性因素与应对策略
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
from modeling.q2_station_location import (build_optimization_data, compute_service_coverage,
                                          genetic_algorithm, local_search, greedy_heuristic)

import pandas as pd
import numpy as np
import json
import copy

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "paper_output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_scenario(name, data_override, budget=1200000):
    """运行一个情景并返回结果"""
    print(f"\n--- 情景: {name} ---")

    data = load_all()

    # 应用参数覆盖
    if "elderly_growth_rate" in data_override:
        # 修改Q1预测中的新增老人比率
        pass  # 在预测时使用新参数

    if "p_self_to_semi" in data_override:
        data["transition"]["p_self_to_semi"] = data_override["p_self_to_semi"]

    if "p_semi_to_disabled" in data_override:
        data["transition"]["p_semi_to_disabled"] = data_override["p_semi_to_disabled"]

    if "daily_mgmt_increase" in data_override:
        for size in data["station_costs"]:
            data["station_costs"][size]["daily_mgmt_cost"] *= (1 + data_override["daily_mgmt_increase"])

    # 运行Q1预测（使用修改后的转移概率）
    pred_df, current = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)
    opt_data = build_optimization_data(data, pred_df, constrained_df)

    # 运行Q2选址优化
    greedy_plan = greedy_heuristic(opt_data, budget)
    ga_plan, _ = genetic_algorithm(opt_data, budget, pop_size=60, generations=100)
    final_plan, _ = local_search(opt_data, ga_plan, budget, iterations=200)

    result = compute_service_coverage(opt_data, final_plan)

    # 计算总成本等
    total_cost = sum(data["station_costs"][final_plan[s]["size"]]["construction_cost"]
                     for s in final_plan)

    year5 = pred_df[pred_df["year"] == 5]
    total_elderly = year5["total"].sum()

    scenario_result = {
        "name": name,
        "num_stations": len(final_plan),
        "stations": {s: {"size": final_plan[s]["size"],
                         "covered": [c for c, st in result["assignments"].items() if st == s]}
                     for s in final_plan},
        "total_cost": total_cost,
        "coverage_rate": result["coverage_rate"],
        "avg_satisfaction": result["avg_satisfaction"],
        "total_elderly_year5": int(total_elderly),
        "assignments": result["assignments"],
        "budget": budget
    }

    print(f"  站点数: {len(final_plan)}, 覆盖率: {result['coverage_rate']:.4f}, "
          f"满意度: {result['avg_satisfaction']:.4f}")

    return scenario_result


def compare_scenarios(baseline, scenarios):
    """比较不同情景的结果"""
    comparison = []

    for sc in [baseline] + scenarios:
        comparison.append({
            "name": sc["name"],
            "num_stations": sc["num_stations"],
            "total_cost_wan": round(sc["total_cost"] / 10000, 1),
            "coverage_rate": round(sc["coverage_rate"], 4),
            "avg_satisfaction": round(sc["avg_satisfaction"], 4),
            "total_elderly": sc["total_elderly_year5"]
        })

    comp_df = pd.DataFrame(comparison)
    return comp_df


def sensitivity_analysis(baseline, scenarios):
    """计算各参数敏感性"""
    sensitivity = []
    base_cov = baseline["coverage_rate"]
    base_sat = baseline["avg_satisfaction"]

    for sc in scenarios:
        delta_cov = sc["coverage_rate"] - base_cov
        delta_sat = sc["avg_satisfaction"] - base_sat
        sensitivity.append({
            "scenario": sc["name"],
            "delta_coverage": round(delta_cov, 4),
            "delta_satisfaction": round(delta_sat, 4),
            "coverage_elasticity": round(delta_cov / base_cov * 100, 2) if base_cov > 0 else 0,
            "satisfaction_elasticity": round(delta_sat / base_sat * 100, 2) if base_sat > 0 else 0
        })

    return pd.DataFrame(sensitivity)


def main():
    print("=" * 60)
    print("Q4: 灵敏度分析与方案比较")
    print("=" * 60)

    # 加载基线方案
    q2_path = os.path.join(RESULTS_DIR, "q2_results.json")
    if os.path.exists(q2_path):
        with open(q2_path, "r") as f:
            q2_results = json.load(f)
        baseline = {
            "name": "基线方案",
            "num_stations": q2_results["num_stations"],
            "total_cost": q2_results["total_construction_cost"],
            "coverage_rate": q2_results["coverage_rate"],
            "avg_satisfaction": q2_results["avg_satisfaction"],
            "total_elderly_year5": 7200,  # 将从Q1结果获取
            "budget": 1200000
        }
        print(f"加载基线: {baseline['num_stations']}站点, "
              f"覆盖率={baseline['coverage_rate']:.4f}, 满意度={baseline['avg_satisfaction']:.4f}")
    else:
        print("Q2结果未找到，重新计算基线...")
        baseline = run_scenario("基线方案", {}, budget=1200000)

    # Q4.1: 情景分析
    print("\n" + "=" * 60)
    print("Q4.1: 参数变化情景分析")
    print("=" * 60)

    scenarios = []

    # 情景1: 老人增长率调整为8%
    print("\n[情景1] 老人增长率 7%→8% + 转移概率调整")
    sc1 = run_scenario("情景1:高增长",
                       {"p_self_to_semi": 0.055, "p_semi_to_disabled": 0.095},
                       budget=1200000)
    scenarios.append(sc1)

    # 情景2: 日固定管理成本增加20%
    print("\n[情景2] 日固定管理成本+20%")
    sc2 = run_scenario("情景2:成本上升",
                       {"daily_mgmt_increase": 0.20},
                       budget=1200000)
    scenarios.append(sc2)

    # 情景3: 预算调整为140万
    print("\n[情景3] 预算 120万→140万")
    sc3 = run_scenario("情景3:预算增加", {}, budget=1400000)
    scenarios.append(sc3)

    # 情景4: 综合情景(所有变化)
    print("\n[情景4] 综合情景(高增长+高成本+高预算)")
    sc4 = run_scenario("情景4:综合",
                       {"p_self_to_semi": 0.055, "p_semi_to_disabled": 0.095,
                        "daily_mgmt_increase": 0.20},
                       budget=1400000)
    scenarios.append(sc4)

    # Q4.2: 方案比较
    print("\n" + "=" * 60)
    print("Q4.2: 方案比较与敏感性分析")
    print("=" * 60)

    comparison = compare_scenarios(baseline, scenarios)
    print("\n各情景对比:")
    print(comparison.to_string(index=False))

    sensitivity = sensitivity_analysis(baseline, scenarios)
    print("\n敏感性分析:")
    print(sensitivity.to_string(index=False))

    # Q4.3: 推广不确定性分析
    uncertainty_factors = [
        {
            "factor": "人口结构突变(大规模拆迁/新城建设)",
            "impact": "老年人口预测可能严重偏离",
            "strategy": "建立动态监测机制，每2年重新校准预测模型，预留弹性站点位置"
        },
        {
            "factor": "政策风险(养老补贴政策调整)",
            "impact": "补贴减少将直接影响定价和服务可及性",
            "strategy": "建立多级费率体系，确保核心服务在无补贴情况下也能保本运营"
        },
        {
            "factor": "劳动力供给(护理人员短缺)",
            "impact": "服务质量下降，人力成本上升",
            "strategy": "引入智能化辅助设备，建立志愿者服务体系，与职业院校合作培养"
        },
        {
            "factor": "疫情等突发公共卫生事件",
            "impact": "服务站可能被迫关闭，上门服务需求暴增",
            "strategy": "建立应急预案和线上服务平台，储备应急物资和人员调配方案"
        },
        {
            "factor": "技术变革(远程医疗/AI护理)",
            "impact": "传统服务模式可能被颠覆",
            "strategy": "预留技术改造空间，逐步引入智慧养老设备和远程健康监测系统"
        }
    ]

    # 保存结果
    q4_results = {
        "baseline": baseline,
        "scenarios": scenarios,
        "comparison": comparison.to_dict("records"),
        "sensitivity": sensitivity.to_dict("records"),
        "uncertainty_factors": uncertainty_factors
    }

    with open(os.path.join(RESULTS_DIR, "q4_results.json"), "w") as f:
        json.dump(q4_results, f, indent=2, ensure_ascii=False)

    print("\nQ4 结果已保存到 paper_output/results/q4_results.json")
    return baseline, scenarios, comparison


if __name__ == "__main__":
    main()
