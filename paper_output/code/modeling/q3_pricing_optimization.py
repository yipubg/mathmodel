"""
Q3: 服务定价与政府补贴优化
3.1 以最大化老人满意度为目标的定价优化模型
3.2 最优定价方案求解
3.3 定价与补贴对服务可及性的影响分析
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all, compute_s3_score, compute_total_satisfaction
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
from modeling.q2_station_location import build_optimization_data, compute_service_coverage, genetic_algorithm, local_search

import pandas as pd
import numpy as np
import json
import random
import copy

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "paper_output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)


def optimize_pricing_for_station(station_load, station_size, station_costs, revenue_data,
                                 base_prices, services, subsidy_per_visit=2,
                                 max_profit_rate=0.08):
    """
    对单个服务站进行定价优化

    目标：最大化老人价格满意度(S3)
    约束：利润率 ≤ 8%，政府补贴限额

    决策变量：各项服务价格
    """
    cap = station_costs[station_size]["max_daily_capacity"]
    daily_mgmt = station_costs[station_size]["daily_mgmt_cost"]
    annual_depreciation = station_costs[station_size]["construction_cost"] / 20.0

    # 每日补贴上限
    subsidy_caps = {"小型": 1000, "中型": 1800, "大型": 2600}
    max_daily_subsidy = subsidy_caps[station_size]

    # 年运营成本总额
    annual_operating_cost = daily_mgmt * 365 + annual_depreciation

    # 使用优化算法寻找最优定价
    # 简化：对每项服务在标准价格的70%-110%范围内搜索
    best_prices = None
    best_s3 = -1

    # 网格搜索
    price_options = {}
    for s in services:
        if s == "紧急救助":
            price_options[s] = [0]  # 免费
            continue
        base = base_prices[s]
        price_options[s] = [base * r for r in [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]]

    # 使用随机搜索
    for _ in range(2000):
        prices = {}
        for s in services:
            prices[s] = random.choice(price_options[s])

        # 计算营收和利润
        daily_revenue = 0
        daily_direct_cost = 0
        for s in services:
            if s == "紧急救助":
                continue
            visit_count = station_load * (revenue_data[s]["revenue_per_time"] / sum(
                revenue_data[x]["revenue_per_time"] for x in services if x != "紧急救助"))
            # 简化：按比例分配
            daily_revenue += prices[s] * station_load * (1.0 / (len(services) - 1))
            daily_direct_cost += revenue_data[s]["cost_per_time"] * station_load * (1.0 / (len(services) - 1))

        # 服务总利润（不含补贴）
        daily_service_profit = daily_revenue - daily_direct_cost

        # 补贴(不超过上限)
        daily_subsidy = min(station_load * subsidy_per_visit, max_daily_subsidy)

        # 年度化
        annual_service_profit = daily_service_profit * 365
        annual_subsidy = daily_subsidy * 365
        annual_total_profit = annual_service_profit + annual_subsidy

        # 利润率检查
        profit_rate = (annual_total_profit - annual_operating_cost) / annual_operating_cost
        if profit_rate > max_profit_rate or profit_rate < 0:
            continue

        # 计算S3价格满意度
        s3_scores = []
        for s in services:
            if s == "紧急救助":
                s3_scores.append(1.0)
                continue
            s3_scores.append(compute_s3_score(prices[s], base_prices[s]))
        avg_s3 = np.mean(s3_scores)

        if avg_s3 > best_s3:
            best_s3 = avg_s3
            best_prices = prices.copy()

    if best_prices is None:
        # 回退到标准价格
        best_prices = {s: base_prices[s] for s in services}
        best_s3 = 1.0

    return best_prices, best_s3


def analyze_accessibility(data, pred_df, station_plan, pricing_plan, coverage_result):
    """
    Q3.3: 分析定价与补贴对不同类型老人服务可及性的影响
    """
    communities = data["communities"]
    revenue = data["revenue"]
    demand = data["demand"]
    cap_data = data["consumption_cap"]
    satisfaction = data["satisfaction"]

    year5 = pred_df[pred_df["year"] == 5]

    services = list(demand.keys())
    elderly_types = ["自理", "半失能", "失能"]
    cap_name_map = {"自理": "自理老人", "半失能": "半失能老人", "失能": "失能老人"}

    results = []
    for _, row in year5.iterrows():
        c = row["community"]
        income = row["monthly_income"]
        assigned_station = coverage_result["assignments"].get(c)

        for et in elderly_types:
            type_map = {"自理": "self_care", "半失能": "semi_disabled", "失能": "disabled"}
            col = type_map[et]
            count = row[col]
            cap_name = cap_name_map.get(et, et)
            cap_rate = cap_data.get(cap_name, 0.30)
            max_spending = income * cap_rate

            if assigned_station:
                prices = pricing_plan.get(assigned_station, {s: revenue[s]["revenue_per_time"] for s in services})
            else:
                prices = {s: revenue[s]["revenue_per_time"] for s in services}

            # 计算月均服务消费
            monthly_cost = 0
            for s in services:
                if s == "紧急救助":
                    continue
                d_rate = demand[s][type_map[et]]
                price = prices.get(s, revenue[s]["revenue_per_time"])
                monthly_cost += d_rate * price

            # 可负担性
            affordable = monthly_cost <= max_spending
            burden_ratio = monthly_cost / income if income > 0 else 0

            # 如果有补贴，计算降价效果
            monthly_cost_no_subsidy = sum(
                demand[s][type_map[et]] * revenue[s]["revenue_per_time"]
                for s in services if s != "紧急救助"
            )

            results.append({
                "community": c,
                "elderly_type": et,
                "elderly_count": count,
                "monthly_income": income,
                "consumption_cap": cap_rate,
                "max_affordable": max_spending,
                "monthly_cost_with_pricing": round(monthly_cost, 1),
                "monthly_cost_standard": round(monthly_cost_no_subsidy, 1),
                "is_affordable": affordable,
                "burden_ratio": round(burden_ratio, 4)
            })

    access_df = pd.DataFrame(results)
    access_df.to_csv(os.path.join(RESULTS_DIR, "q3_accessibility.csv"), index=False)

    # 汇总统计
    summary = access_df.groupby("elderly_type").agg(
        total_elderly=("elderly_count", "sum"),
        affordable_count=("is_affordable", lambda x: sum(x) * access_df.loc[x.index, "elderly_count"].sum() / len(x)),
        avg_burden=("burden_ratio", "mean"),
        avg_monthly_cost=("monthly_cost_with_pricing", "mean")
    ).reset_index()

    # 修正可负担老人计数
    for i, row_data in summary.iterrows():
        et = row_data["elderly_type"]
        sub = access_df[access_df["elderly_type"] == et]
        total = sub["elderly_count"].sum()
        affordable_count = sub[sub["is_affordable"]]["elderly_count"].sum()
        summary.at[i, "affordable_count"] = int(affordable_count)
        summary.at[i, "total_elderly"] = int(total)
        summary.at[i, "accessibility_rate"] = round(affordable_count / total, 4) if total > 0 else 0

    return access_df, summary


def main():
    print("=" * 60)
    print("Q3: 服务定价与政府补贴优化")
    print("=" * 60)

    # 加载数据
    data = load_all()
    pred_df, _ = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)

    opt_data = build_optimization_data(data, pred_df, constrained_df)

    # 从Q2加载最优方案
    q2_path = os.path.join(RESULTS_DIR, "q2_results.json")
    if os.path.exists(q2_path):
        with open(q2_path, "r") as f:
            q2_results = json.load(f)
        print(f"加载Q2最优方案: {q2_results['num_stations']}个站点")
        station_plan = {}
        for s, info in q2_results["stations"].items():
            station_plan[s] = {"size": info["size"]}
    else:
        # 如果Q2还没运行，先用贪心方案
        print("Q2结果未找到，使用贪心方案作为基础")
        from modeling.q2_station_location import greedy_heuristic
        station_plan = greedy_heuristic(opt_data, 1200000)

    coverage = compute_service_coverage(opt_data, station_plan)

    revenue = data["revenue"]
    services = list(revenue.keys())
    base_prices = {s: revenue[s]["revenue_per_time"] for s in services}

    # Q3.1 & Q3.2: 优化每个服务站的定价
    print("\n--- 各服务站最优定价 ---")
    all_pricing = {}
    for s, plan in station_plan.items():
        load = coverage["station_load"].get(s, 0)
        prices, s3 = optimize_pricing_for_station(
            load, plan["size"], opt_data["station_costs"],
            revenue, base_prices, services
        )
        all_pricing[s] = prices
        print(f"\n站点 {s} ({plan['size']}):")
        for sv in services:
            base = base_prices[sv]
            opt_price = prices[sv]
            change = (opt_price - base) / base * 100 if base > 0 else 0
            print(f"  {sv}: {opt_price:.1f}元/次 (标准价{base}元,变动{change:+.1f}%)")
        print(f"  平均价格满意度S3: {s3:.4f}")

    # 将定价方案加入站点计划
    full_plan = {}
    for s in station_plan:
        full_plan[s] = {"size": station_plan[s]["size"], "prices": all_pricing[s]}

    # 重新计算带定价的覆盖和满意度
    new_coverage = compute_service_coverage(opt_data, full_plan)

    # 计算年度利润和利润率
    print("\n--- 年度利润与利润率 ---")
    station_costs = opt_data["station_costs"]
    profit_results = {}
    for s, plan in full_plan.items():
        size = plan["size"]
        daily_mgmt = station_costs[size]["daily_mgmt_cost"]
        construction = station_costs[size]["construction_cost"]
        annual_depreciation = construction / 20.0
        annual_operating = daily_mgmt * 365 + annual_depreciation

        daily_load = coverage["station_load"].get(s, 0)

        # 收入估算
        daily_revenue = 0
        daily_cost = 0
        prices = plan["prices"]
        n_services = max(1, len([x for x in services if x != "紧急救助"]))
        for sv in services:
            if sv == "紧急救助":
                daily_cost += revenue[sv]["cost_per_time"] * daily_load * (1.0 / n_services)
                continue
            daily_revenue += prices[sv] * daily_load * (1.0 / n_services)
            daily_cost += revenue[sv]["cost_per_time"] * daily_load * (1.0 / n_services)

        # 补贴
        subsidy_caps = {"小型": 1000, "中型": 1800, "大型": 2600}
        daily_subsidy = min(daily_load * 2, subsidy_caps[size])

        annual_revenue = daily_revenue * 365
        annual_subsidy = daily_subsidy * 365
        annual_total = annual_revenue + annual_subsidy - daily_cost * 365

        profit_rate = (annual_total - annual_operating) / annual_operating

        profit_results[s] = {
            "annual_revenue": round(annual_revenue, 0),
            "annual_subsidy": round(annual_subsidy, 0),
            "annual_direct_cost": round(daily_cost * 365, 0),
            "annual_operating_cost": round(annual_operating, 0),
            "annual_profit": round(annual_total, 0),
            "profit_rate": round(profit_rate, 4)
        }
        print(f"站点 {s}: 年营收={annual_revenue:.0f}元, 年补贴={annual_subsidy:.0f}元, "
              f"年利润={annual_total:.0f}元, 利润率={profit_rate*100:.2f}%")

    # Q3.3: 可及性分析
    print("\n--- 服务可及性分析 ---")
    access_df, access_summary = analyze_accessibility(data, pred_df, full_plan, all_pricing, coverage)

    print("\n各类型老人服务可及性:")
    for _, row_data in access_summary.iterrows():
        print(f"  {row_data['elderly_type']}: 共{row_data['total_elderly']}人, "
              f"可负担{row_data['affordable_count']}人, "
              f"可及率={row_data['accessibility_rate']*100:.1f}%, "
              f"月均消费={row_data['avg_monthly_cost']:.1f}元")

    # 保存结果
    q3_results = {
        "pricing_plan": {s: all_pricing[s] for s in all_pricing},
        "station_profits": profit_results,
        "accessibility_summary": access_summary.to_dict("records"),
        "satisfaction_by_community": {c: new_coverage["satisfaction_scores"].get(c, {})
                                     for c in data["communities"]},
        "avg_satisfaction": new_coverage["avg_satisfaction"]
    }

    with open(os.path.join(RESULTS_DIR, "q3_results.json"), "w") as f:
        json.dump(q3_results, f, indent=2, ensure_ascii=False)

    print("\nQ3 结果已保存到 paper_output/results/q3_results.json")
    return full_plan, new_coverage, profit_results


if __name__ == "__main__":
    main()
