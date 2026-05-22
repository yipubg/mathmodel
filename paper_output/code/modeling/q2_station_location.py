"""
Q2: 服务站选址与规模优化
2.1 多目标优化模型（遗传算法）：最大化覆盖率和服务满意度
2.2 算法设计与时间复杂度分析
2.3 最优方案输出与模型局限性分析
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_processing.load_data import load_all, compute_s1_score, compute_s2_score, compute_s3_score, compute_total_satisfaction
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
import pandas as pd
import numpy as np
import json
import random
import copy

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "paper_output")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# 随机种子保证可复现
random.seed(42)
np.random.seed(42)


def build_optimization_data(data, pred_df, constrained_df):
    """构建优化模型所需的数据结构"""
    communities = data["communities"]
    dist_matrix = data["distance_matrix"]
    station_costs = data["station_costs"]
    revenue = data["revenue"]
    satisfaction = data["satisfaction"]

    # 获取第5年末每个小区的总约束需求(人次/月)
    comm_demand = constrained_df.groupby("community")["constrained_demand"].sum().to_dict()
    # 转换为每日需求
    daily_demand = {c: comm_demand.get(c, 0) / 30.0 for c in communities}

    # 获取第5年末每个小区各类老人数
    year5 = pred_df[pred_df["year"] == 5]
    elderly_count = {}
    for _, row in year5.iterrows():
        elderly_count[row["community"]] = row["total"]

    # 每个小区的月收入
    income_data = {}
    for _, row in year5.iterrows():
        income_data[row["community"]] = row["monthly_income"]

    # 服务标准价格(用于计算S3)
    base_prices = {s: revenue[s]["revenue_per_time"] for s in revenue}

    return {
        "communities": communities,
        "dist_matrix": dist_matrix,
        "station_costs": station_costs,
        "daily_demand": daily_demand,
        "elderly_count": elderly_count,
        "income_data": income_data,
        "base_prices": base_prices,
        "satisfaction": satisfaction
    }


def compute_service_coverage(opt_data, station_plan):
    """
    给定一个站点方案，计算每个小区的分配、满意度、覆盖率

    station_plan: dict like {community: {"size": "小型", "prices": {...}}}

    分配规则：每个小区选择满意度最高的服务站
    距离>1000m的不产生有效服务需求
    """
    communities = opt_data["communities"]
    dist_matrix = opt_data["dist_matrix"]
    station_costs = opt_data["station_costs"]
    daily_demand = opt_data["daily_demand"]
    elderly_count = opt_data["elderly_count"]
    base_prices = opt_data["base_prices"]

    station_locations = list(station_plan.keys())
    if not station_locations:
        return {"feasible": False, "coverage_rate": 0, "avg_satisfaction": 0, "assignments": {},
                "station_load": {}, "satisfaction_scores": {}, "covered_elderly": 0,
                "total_elderly": sum(elderly_count.values())}

    assignments = {}
    satisfaction_scores = {}
    station_load = {s: 0.0 for s in station_locations}

    for c in communities:
        best_s = None
        best_satisfaction = -1
        best_components = None

        for s in station_locations:
            d = dist_matrix[c][s]
            if d > 1000:
                continue  # 超出有效服务半径

            size = station_plan[s]["size"]
            cap = station_costs[size]["max_daily_capacity"]

            # 计算当前负载率(预估)
            current_load = station_load[s] / cap if cap > 0 else 0

            # 初始价格使用标准价格
            price_list = station_plan[s].get("prices", base_prices)
            avg_price = np.mean(list(price_list.values()))
            avg_base = np.mean(list(base_prices.values()))

            sat, components = compute_total_satisfaction(d, current_load, avg_price, avg_base)

            if sat > best_satisfaction:
                best_satisfaction = sat
                best_s = s
                best_components = components

        if best_s is not None:
            assignments[c] = best_s
            satisfaction_scores[c] = {"total": best_satisfaction, "components": best_components}
            station_load[best_s] += daily_demand[c]

    # 检查各站点容量 (软约束，超载惩罚)
    overload_penalty = 0
    for s in station_locations:
        size = station_plan[s]["size"]
        cap = station_costs[size]["max_daily_capacity"]
        if station_load[s] > cap:
            overload_penalty += (station_load[s] - cap) / cap  # 超载比例作为惩罚

    covered_elderly = sum(elderly_count[c] for c in assignments)
    total_elderly = sum(elderly_count.values())
    coverage_rate = covered_elderly / total_elderly if total_elderly > 0 else 0

    # 使用最终负载率重新计算S2满意度（而非分配过程中的增量负载率）
    for c in assignments:
        s = assignments[c]
        d = dist_matrix[c][s]
        size = station_plan[s]["size"]
        cap = station_costs[size]["max_daily_capacity"]
        final_load_rate = station_load[s] / cap if cap > 0 else 0
        s1 = compute_s1_score(d)
        s2 = compute_s2_score(final_load_rate)
        # 初始价格使用标准价格
        price_list = station_plan[s].get("prices", base_prices)
        avg_price = np.mean(list(price_list.values()))
        avg_base = np.mean(list(base_prices.values()))
        s3 = compute_s3_score(avg_price, avg_base)
        total_s = 0.2 * s1 + 0.3 * s2 + 0.5 * s3
        satisfaction_scores[c] = {"total": total_s, "components": {"s1": s1, "s2": s2, "s3": s3}}

    avg_satisfaction = np.mean([s["total"] for s in satisfaction_scores.values()]) if satisfaction_scores else 0

    return {
        "coverage_rate": coverage_rate,
        "avg_satisfaction": avg_satisfaction,
        "assignments": assignments,
        "station_load": station_load,
        "satisfaction_scores": satisfaction_scores,
        "covered_elderly": covered_elderly,
        "total_elderly": total_elderly,
        "overload_penalty": overload_penalty
    }


def compute_station_profit(opt_data, station_plan, coverage_result):
    """计算每个服务站的年度利润"""
    station_costs = opt_data["station_costs"]
    revenue = opt_data if hasattr(opt_data, 'revenue') else None

    profits = {}
    for s, plan in station_plan.items():
        size = plan["size"]
        daily_mgmt = station_costs[size]["daily_mgmt_cost"]
        construction = station_costs[size]["construction_cost"]

        # 年折旧
        annual_depreciation = construction / 20.0

        # 年运营成本
        annual_operating = daily_mgmt * 365 + annual_depreciation

        # 服务人次(日)
        daily_visits = coverage_result["station_load"].get(s, 0)

        # 年服务收入(简化：假设每日有效人次按标准价格)
        annual_revenue_est = daily_visits * 365 * 15  # 粗略估计：平均每次15元营收

        # 年度利润
        annual_profit = annual_revenue_est - daily_mgmt * 365
        profit_rate = (annual_profit) / annual_operating if annual_operating > 0 else 0

        profits[s] = {
            "annual_revenue": round(annual_revenue_est, 0),
            "annual_operating_cost": round(annual_operating, 0),
            "annual_profit": round(annual_profit, 0),
            "profit_rate": round(profit_rate, 4)
        }

    return profits


def evaluate_solution(opt_data, station_plan):
    """评估方案的适应度（多目标加权，超载惩罚）"""
    result = compute_service_coverage(opt_data, station_plan)

    if result["coverage_rate"] == 0:
        return -1000.0

    # 目标：最大化覆盖率 + 满意度 - 超载惩罚
    penalty = result.get("overload_penalty", 0)
    fitness = 0.5 * result["coverage_rate"] + 0.5 * result["avg_satisfaction"] - 0.3 * penalty
    return fitness


def generate_random_plan(opt_data, budget=1200000):
    """随机生成满足预算约束的站点方案"""
    communities = opt_data["communities"]
    station_costs = opt_data["station_costs"]

    sizes = ["小型", "中型", "大型"]
    # Shuffle to get random selection
    shuffled = list(communities)
    random.shuffle(shuffled)
    n_stations = random.randint(1, min(5, len(communities)))

    plan = {}
    total_cost = 0
    for s in shuffled:
        if len(plan) >= n_stations:
            break
        size = random.choice(sizes)
        cost = station_costs[size]["construction_cost"]
        if total_cost + cost <= budget:
            plan[s] = {"size": size}
            total_cost += cost

    if not plan:
        # Ensure at least 1 station
        s = random.choice(communities)
        plan[s] = {"size": "小型"}

    return plan


def crossover(parent1, parent2, budget=1200000):
    """交叉操作：合并两个父代的站点位置"""
    all_locs = list(set(list(parent1.keys()) + list(parent2.keys())))
    if len(all_locs) <= 1:
        return copy.deepcopy(parent1)

    n_child = random.randint(1, min(len(all_locs), 5))
    child_locs = random.sample(all_locs, n_child)

    child = {}
    total_cost = 0
    station_costs = {"小型": 180000, "中型": 320000, "大型": 450000}

    for loc in child_locs:
        # 随机从父代继承规模
        if loc in parent1 and loc in parent2:
            size = random.choice([parent1[loc]["size"], parent2[loc]["size"]])
        elif loc in parent1:
            size = parent1[loc]["size"]
        else:
            size = parent2[loc]["size"]

        cost = station_costs[size]
        if total_cost + cost <= budget:
            child[loc] = {"size": size}
            total_cost += cost

    return child if child else copy.deepcopy(parent1)


def mutate(plan, opt_data, budget=1200000, mutation_rate=0.3):
    """变异操作"""
    communities = opt_data["communities"]
    station_costs = {"小型": 180000, "中型": 320000, "大型": 450000}
    sizes = ["小型", "中型", "大型"]

    new_plan = copy.deepcopy(plan)

    if random.random() < mutation_rate:
        # 随机操作: 添加、删除或修改站点
        op = random.choice(["add", "remove", "change_size", "relocate"])

        if op == "add" and len(new_plan) < 5:
            available = [c for c in communities if c not in new_plan]
            if available:
                new_loc = random.choice(available)
                size = random.choice(sizes)
                current_cost = sum(station_costs[new_plan[l]["size"]] for l in new_plan)
                if current_cost + station_costs[size] <= budget:
                    new_plan[new_loc] = {"size": size}

        elif op == "remove" and len(new_plan) > 1:
            remove_loc = random.choice(list(new_plan.keys()))
            del new_plan[remove_loc]

        elif op == "change_size" and new_plan:
            loc = random.choice(list(new_plan.keys()))
            current_cost = sum(station_costs[new_plan[l]["size"]] for l in new_plan)
            old_cost = station_costs[new_plan[loc]["size"]]
            available_sizes = [sz for sz in sizes
                             if current_cost - old_cost + station_costs[sz] <= budget
                             and sz != new_plan[loc]["size"]]
            if available_sizes:
                new_plan[loc]["size"] = random.choice(available_sizes)

        elif op == "relocate" and new_plan:
            old_loc = random.choice(list(new_plan.keys()))
            available = [c for c in communities if c not in new_plan]
            if available:
                new_loc = random.choice(available)
                new_plan[new_loc] = new_plan.pop(old_loc)

    return new_plan


def genetic_algorithm(opt_data, budget=1200000, pop_size=100, generations=200):
    """遗传算法求解服务站选址优化"""
    print(f"  遗传算法: 种群={pop_size}, 迭代={generations}")

    # 初始化种群
    population = []
    for _ in range(pop_size):
        plan = generate_random_plan(opt_data, budget)
        fitness = evaluate_solution(opt_data, plan)
        population.append({"plan": plan, "fitness": fitness})

    best_solution = None
    best_fitness = -float("inf")

    for gen in range(generations):
        # 按适应度排序
        population.sort(key=lambda x: x["fitness"], reverse=True)

        if population[0]["fitness"] > best_fitness:
            best_fitness = population[0]["fitness"]
            best_solution = copy.deepcopy(population[0]["plan"])

        # 精英保留
        elite_count = max(2, pop_size // 10)
        new_population = population[:elite_count]

        # 交叉和变异
        while len(new_population) < pop_size:
            # 锦标赛选择
            parent1 = random.choice(population[:pop_size // 2])["plan"]
            parent2 = random.choice(population[:pop_size // 2])["plan"]

            child_plan = crossover(parent1, parent2, budget)
            child_plan = mutate(child_plan, opt_data, budget)

            fitness = evaluate_solution(opt_data, child_plan)
            new_population.append({"plan": child_plan, "fitness": fitness})

        population = new_population

        if (gen + 1) % 50 == 0:
            print(f"    代 {gen+1}: 最佳适应度 = {best_fitness:.4f}")

    return best_solution, best_fitness


def greedy_heuristic(opt_data, budget=1200000):
    """贪心启发式算法作为基线对比"""
    communities = opt_data["communities"]
    dist_matrix = opt_data["dist_matrix"]
    station_costs = opt_data["station_costs"]
    elderly_count = opt_data["elderly_count"]
    daily_demand = opt_data["daily_demand"]

    sizes = ["大型", "中型", "小型"]
    selected = {}
    remaining_budget = budget
    uncovered = set(communities)

    # 按老年人口排序，优先在人口多的社区建站
    sorted_by_elderly = sorted(elderly_count.items(), key=lambda x: x[1], reverse=True)

    for c, _ in sorted_by_elderly:
        if remaining_budget <= 0 or not uncovered:
            break

        # 计算以c为站点能覆盖的社区
        coverable = [x for x in uncovered if dist_matrix[c][x] <= 1000]
        coverable_demand = sum(daily_demand.get(x, 0) for x in coverable)

        # 选择合适规模 (允许适当超载，GA会进一步优化)
        for size in sizes:
            cost = station_costs[size]["construction_cost"]
            cap = station_costs[size]["max_daily_capacity"]
            if cost <= remaining_budget and coverable_demand <= cap * 1.3:
                selected[c] = {"size": size}
                remaining_budget -= cost
                for x in coverable:
                    uncovered.discard(x)
                break
        else:
            # 如果所有规模都不满足，选最大的能负担的
            for size in sizes:
                cost = station_costs[size]["construction_cost"]
                if cost <= remaining_budget:
                    selected[c] = {"size": size}
                    remaining_budget -= cost
                    for x in coverable:
                        uncovered.discard(x)
                    break

    return selected


def local_search(opt_data, initial_plan, budget=1200000, iterations=500):
    """局部搜索进一步优化"""
    communities = opt_data["communities"]
    station_costs = opt_data["station_costs"]  # dict mapping size name to cost dict
    sizes = ["小型", "中型", "大型"]

    current_plan = copy.deepcopy(initial_plan)
    current_fitness = evaluate_solution(opt_data, current_plan)

    for _ in range(iterations):
        improved = False

        # 尝试各种邻域操作
        operations = []

        # 修改规模
        for s in current_plan:
            for sz in sizes:
                if sz != current_plan[s]["size"]:
                    new_plan = copy.deepcopy(current_plan)
                    new_plan[s]["size"] = sz
                    new_cost = sum(station_costs[new_plan[l]["size"]]["construction_cost"] for l in new_plan)
                    if new_cost <= budget:
                        operations.append(new_plan)

        # 替换位置
        for s in current_plan:
            available = [c for c in communities if c not in current_plan]
            for new_loc in random.sample(available, min(3, len(available))):
                new_plan = copy.deepcopy(current_plan)
                new_plan[new_loc] = new_plan.pop(s)
                operations.append(new_plan)

        # 添加站点
        if len(current_plan) < 5:
            available = [c for c in communities if c not in current_plan]
            for new_loc in random.sample(available, min(3, len(available))):
                current_cost = sum(station_costs[current_plan[l]["size"]]["construction_cost"] for l in current_plan)
                for sz in sizes:
                    if current_cost + station_costs[sz]["construction_cost"] <= budget:
                        new_plan = copy.deepcopy(current_plan)
                        new_plan[new_loc] = {"size": sz}
                        operations.append(new_plan)

        # 删除站点
        if len(current_plan) > 1:
            for s in current_plan:
                new_plan = copy.deepcopy(current_plan)
                del new_plan[s]
                operations.append(new_plan)

        # 评估所有邻域解
        found_better = False
        for new_plan in operations:
            fitness = evaluate_solution(opt_data, new_plan)
            if fitness > current_fitness:
                current_plan = new_plan
                current_fitness = fitness
                found_better = True
                break

        if not found_better:
            break

    return current_plan, current_fitness


def main():
    print("=" * 60)
    print("Q2: 服务站选址与规模优化")
    print("=" * 60)

    # 加载数据和Q1结果
    data = load_all()
    pred_df, _ = predict_elderly_population(data)
    constrained_df = predict_constrained_demand(data, pred_df)

    opt_data = build_optimization_data(data, pred_df, constrained_df)

    BUDGET = 1200000  # 120万元

    # Baseline: 贪心算法
    print("\n--- 基线方案: 贪心启发式 ---")
    greedy_plan = greedy_heuristic(opt_data, BUDGET)
    greedy_result = compute_service_coverage(opt_data, greedy_plan)
    greedy_fitness = evaluate_solution(opt_data, greedy_plan)
    print(f"  贪心方案: {len(greedy_plan)}个站点")
    for s, p in greedy_plan.items():
        print(f"    站点{s}: 规模={p['size']}")
    print(f"  覆盖率: {greedy_result['coverage_rate']:.4f}")
    print(f"  平均满意度: {greedy_result['avg_satisfaction']:.4f}")

    # 遗传算法
    print("\n--- 优化方案: 遗传算法 ---")
    ga_plan, ga_fitness = genetic_algorithm(opt_data, BUDGET, pop_size=80, generations=150)

    # 局部搜索精化
    print("\n--- 局部搜索精化 ---")
    final_plan, final_fitness = local_search(opt_data, ga_plan, BUDGET, iterations=300)

    final_result = compute_service_coverage(opt_data, final_plan)
    profits = compute_station_profit(opt_data, final_plan, final_result)

    # 输出结果
    print("\n" + "=" * 60)
    print("最优方案")
    print("=" * 60)
    print(f"站点总数: {len(final_plan)}")
    total_cost = sum(opt_data["station_costs"][final_plan[s]["size"]]["construction_cost"]
                     for s in final_plan)
    print(f"总建设成本: {total_cost/10000:.1f}万元")

    for s in sorted(final_plan.keys()):
        p = final_plan[s]
        covered = [c for c, st in final_result["assignments"].items() if st == s]
        print(f"\n站点 {s}:")
        print(f"  规模: {p['size']}")
        print(f"  建设成本: {opt_data['station_costs'][p['size']]['construction_cost']/10000:.1f}万元")
        print(f"  日服务能力: {opt_data['station_costs'][p['size']]['max_daily_capacity']}人次")
        print(f"  覆盖小区: {covered}")
        load = final_result["station_load"].get(s, 0)
        cap = opt_data["station_costs"][p['size']]["max_daily_capacity"]
        print(f"  日负载: {load:.1f}人次 (负载率: {load/cap*100:.1f}%)")
        if s in profits:
            print(f"  预计年利润: {profits[s]['annual_profit']:.0f}元")

    print(f"\n服务覆盖率: {final_result['coverage_rate']*100:.2f}%")
    print(f"平均满意度: {final_result['avg_satisfaction']:.4f}")

    # 各小区满意度
    print("\n各小区满意度:")
    for c in sorted(final_result["satisfaction_scores"].keys()):
        ss = final_result["satisfaction_scores"][c]
        station = final_result["assignments"][c]
        dist = opt_data["dist_matrix"][c][station]
        print(f"  {c}: 站点={station}, 距离={dist}m, S={ss['total']:.4f} "
              f"(S1={ss['components']['s1']:.2f}, S2={ss['components']['s2']:.2f}, S3={ss['components']['s3']:.2f})")

    # 保存结果
    q2_results = {
        "num_stations": len(final_plan),
        "total_construction_cost": total_cost,
        "stations": {s: {"size": final_plan[s]["size"],
                         "covered_communities": [c for c, st in final_result["assignments"].items() if st == s],
                         "daily_load": final_result["station_load"].get(s, 0),
                         "annual_profit": profits.get(s, {}).get("annual_profit", 0)}
                     for s in final_plan},
        "coverage_rate": final_result["coverage_rate"],
        "avg_satisfaction": final_result["avg_satisfaction"],
        "assignments": final_result["assignments"],
        "satisfaction_scores": {c: final_result["satisfaction_scores"][c] for c in final_result["satisfaction_scores"]},
        "greedy_baseline": {
            "num_stations": len(greedy_plan),
            "coverage_rate": greedy_result["coverage_rate"],
            "avg_satisfaction": greedy_result["avg_satisfaction"]
        }
    }

    with open(os.path.join(RESULTS_DIR, "q2_results.json"), "w") as f:
        json.dump(q2_results, f, indent=2, ensure_ascii=False)

    print("\nQ2 结果已保存到 paper_output/results/q2_results.json")
    return final_plan, final_result


if __name__ == "__main__":
    main()
