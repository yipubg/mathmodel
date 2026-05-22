"""
Q1: 未来五年老人数量与服务需求量预测
1.1 老人数量递推预测模型
1.2 理论月需求次数预测
1.3 考虑消费约束的实际需求预测
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all, compute_s1_score, compute_s2_score, compute_s3_score
import pandas as pd
import numpy as np
import json

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))  # up to project root
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "paper_output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def predict_elderly_population(data):
    """
    Q1.1: 老人数量递推预测模型

    模型假设：
    - 年自然死亡率: 5%
    - 年新增老人(刚满60岁): 当前老年人口的7%
    - 失能不能恢复为自理/半失能
    - 半失能不能恢复为自理
    - 自理→半失能转移概率: p1 = 0.045
    - 半失能→失能转移概率: p2 = 0.1

    递推公式:
    每年末:
    - 新增老人 = 年初老年总人口 * 7%
    - 自然死亡 = 年初各类老人 * 5%
    - 转移: 自理→半失能 = 自理 * 0.045
    - 转移: 半失能→失能 = 半失能 * 0.1
    - 新增老人按当前比例分配到各类(全部进入自理)

    递推方程:
    S_{t+1} = S_t * (1 - 0.05 - 0.045) + new_elderly_t
    H_{t+1} = H_t * (1 - 0.05 - 0.1) + S_t * 0.045
    D_{t+1} = D_t * (1 - 0.05) + H_t * 0.1
    """
    pop_df = data["population"]
    transition = data["transition"]

    p_self_to_semi = transition["p_self_to_semi"]      # 0.045
    p_semi_to_dis = transition["p_semi_to_disabled"]    # 0.1
    death_rate = 0.05
    new_elderly_rate = 0.07

    communities = pop_df["community"].tolist()

    # Initialize with current data
    current = {}
    for _, row in pop_df.iterrows():
        c = row["community"]
        current[c] = {
            "self_care": row["self_care"],
            "semi_disabled": row["semi_disabled"],
            "disabled": row["disabled"],
            "total": row["elderly_total"],
            "monthly_income": row["monthly_income"]
        }

    # Predict for 5 years
    results = {c: {"year0": {
        "self_care": current[c]["self_care"],
        "semi_disabled": current[c]["semi_disabled"],
        "disabled": current[c]["disabled"],
        "total": current[c]["total"]
    }} for c in communities}

    for year in range(1, 6):
        for c in communities:
            prev = results[c][f"year{year-1}"]
            prev_total = prev["total"]
            S, H, D = prev["self_care"], prev["semi_disabled"], prev["disabled"]

            # New elderly entering (all self-care)
            new_elderly = prev_total * new_elderly_rate

            # Deaths
            death_S = S * death_rate
            death_H = H * death_rate
            death_D = D * death_rate

            # Transitions
            trans_S_to_H = S * p_self_to_semi
            trans_H_to_D = H * p_semi_to_dis

            # Next year values
            S_next = S - death_S - trans_S_to_H + new_elderly
            H_next = H - death_H + trans_S_to_H - trans_H_to_D
            D_next = D - death_D + trans_H_to_D

            # Round to integers
            S_next = max(0, round(S_next))
            H_next = max(0, round(H_next))
            D_next = max(0, round(D_next))

            total_next = S_next + H_next + D_next

            results[c][f"year{year}"] = {
                "self_care": S_next,
                "semi_disabled": H_next,
                "disabled": D_next,
                "total": total_next
            }

    # Convert to DataFrame
    rows = []
    for c in communities:
        for year in range(0, 6):
            d = results[c][f"year{year}"]
            rows.append({
                "community": c,
                "year": year,
                "self_care": d["self_care"],
                "semi_disabled": d["semi_disabled"],
                "disabled": d["disabled"],
                "total": d["total"],
                "monthly_income": current[c]["monthly_income"]
            })

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(os.path.join(RESULTS_DIR, "q1_population_prediction.csv"), index=False)

    return pred_df, current


def predict_service_demand(data, pred_df):
    """
    Q1.2: 预测第5年末每个小区各项服务的理论月需求次数
    理论需求 = 各类老人数量 × 各类老人月均服务需求次数（不考虑消费约束）
    """
    demand = data["demand"]
    services = list(demand.keys())

    year5 = pred_df[pred_df["year"] == 5].copy()

    results = []
    for _, row in year5.iterrows():
        c = row["community"]
        for s in services:
            d = demand[s]
            self_demand = row["self_care"] * d["self_care"]
            semi_demand = row["semi_disabled"] * d["semi_disabled"]
            dis_demand = row["disabled"] * d["disabled"]
            total = self_demand + semi_demand + dis_demand

            results.append({
                "community": c,
                "service": s,
                "self_care_demand": round(self_demand),
                "semi_disabled_demand": round(semi_demand),
                "disabled_demand": round(dis_demand),
                "total_theoretical_demand": round(total)
            })

    theory_df = pd.DataFrame(results)
    theory_df.to_csv(os.path.join(RESULTS_DIR, "q1_theoretical_demand.csv"), index=False)

    return theory_df


def predict_constrained_demand(data, pred_df):
    """
    Q1.3: 考虑消费约束的实际需求预测

    消费约束：
    - 自理老人: 月服务消费 ≤ 月收入的20%
    - 半失能老人: ≤ 25%
    - 失能老人: ≤ 30%

    计算每类老人按照标准价格下的理论消费金额，如果超过上限则按比例缩减
    """
    demand = data["demand"]
    revenue = data["revenue"]
    cap_data = data["consumption_cap"]
    services = list(demand.keys())

    year5 = pred_df[pred_df["year"] == 5].copy()

    results = []
    for _, row in year5.iterrows():
        c = row["community"]
        income = row["monthly_income"]

        # cap_data keys are from the sheet: "自理老人", "半失能老人", "失能老人"
        cap_name_map = {"自理": "自理老人", "半失能": "半失能老人", "失能": "失能老人"}
        for cat_key, cat_name, cat_col in [
            ("self_care", "自理", "self_care"),
            ("semi_disabled", "半失能", "semi_disabled"),
            ("disabled", "失能", "disabled")
        ]:
            cap_rate = cap_data.get(cap_name_map.get(cat_name, cat_name), 0.30)
            max_spending = income * cap_rate
            num_elderly = row[cat_col]

            # Calculate total theoretical cost at standard prices
            total_theoretical_cost = 0
            for s in services:
                if s == "紧急救助":
                    continue  # free
                d_rate = demand[s][cat_key]
                price = revenue[s]["revenue_per_time"]
                total_theoretical_cost += d_rate * price

            # Scale factor if over budget
            if total_theoretical_cost > max_spending and total_theoretical_cost > 0:
                scale_factor = max_spending / total_theoretical_cost
            else:
                scale_factor = 1.0

            for s in services:
                d_rate = demand[s][cat_key]
                theoretical = d_rate * num_elderly
                constrained = theoretical * scale_factor

                results.append({
                    "community": c,
                    "service": s,
                    "elderly_type": cat_name,
                    "elderly_count": num_elderly,
                    "demand_rate": d_rate,
                    "theoretical_demand": round(theoretical),
                    "scale_factor": round(scale_factor, 4),
                    "constrained_demand": round(constrained)
                })

    constrained_df = pd.DataFrame(results)
    constrained_df.to_csv(os.path.join(RESULTS_DIR, "q1_constrained_demand.csv"), index=False)

    # Also create a summary by community
    summary = constrained_df.groupby(["community", "elderly_type"]).agg(
        total_theoretical=("theoretical_demand", "sum"),
        total_constrained=("constrained_demand", "sum")
    ).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "q1_demand_summary.csv"), index=False)

    return constrained_df


def main():
    print("=" * 60)
    print("Q1: 未来五年老人数量与服务需求量预测")
    print("=" * 60)

    data = load_all()

    # Q1.1
    print("\n--- Q1.1: 老人数量递推预测 ---")
    pred_df, current = predict_elderly_population(data)

    year5 = pred_df[pred_df["year"] == 5]
    print("\n第5年末各小区老人数量预测:")
    print(year5[["community", "self_care", "semi_disabled", "disabled", "total"]].to_string(index=False))

    total_elderly_year5 = year5["total"].sum()
    print(f"\n第5年末区域老年总人口: {total_elderly_year5}")

    # Q1.2
    print("\n--- Q1.2: 理论月需求次数预测 ---")
    theory_df = predict_service_demand(data, pred_df)
    total_theory = theory_df.groupby("service")["total_theoretical_demand"].sum()
    print("\n第5年末各服务理论月需求总量:")
    for s, v in total_theory.items():
        print(f"  {s}: {v} 次/月")

    # Q1.3
    print("\n--- Q1.3: 考虑消费约束的实际需求预测 ---")
    constrained_df = predict_constrained_demand(data, pred_df)

    # Summary
    summary = constrained_df.groupby("community").agg(
        theoretical_total=("theoretical_demand", "sum"),
        constrained_total=("constrained_demand", "sum")
    ).reset_index()
    summary["constraint_ratio"] = summary["constrained_total"] / summary["theoretical_total"]

    print("\n各小区消费约束影响:")
    print(summary.to_string(index=False))
    print(f"\n总体约束比例: {summary['constrained_total'].sum() / summary['theoretical_total'].sum():.4f}")

    # Save Q1 results as JSON
    q1_results = {
        "year5_population": year5[["community", "self_care", "semi_disabled", "disabled", "total"]].to_dict("records"),
        "total_elderly_year5": int(total_elderly_year5),
        "theoretical_demand_summary": {s: int(v) for s, v in total_theory.items()},
        "constraint_summary": summary.to_dict("records"),
        "overall_constraint_ratio": round(summary["constrained_total"].sum() / summary["theoretical_total"].sum(), 4)
    }

    with open(os.path.join(RESULTS_DIR, "q1_results.json"), "w") as f:
        json.dump(q1_results, f, indent=2, ensure_ascii=False)

    print("\nQ1 结果已保存到 paper_output/results/")
    return pred_df, theory_df, constrained_df


if __name__ == "__main__":
    main()
