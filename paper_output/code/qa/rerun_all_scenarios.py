"""
完整重跑Q2+Q4所有情景（使用修复后的S2最终利用率计算）
"""
import sys, os, json, copy, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
random.seed(42)
np.random.seed(42)

from data_processing.load_data import load_all, compute_s1_score, compute_s2_score
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
from modeling.q2_station_location import (build_optimization_data, compute_service_coverage,
                                          genetic_algorithm, local_search, greedy_heuristic)

data = load_all()
pred_df, _ = predict_elderly_population(data)
constrained_df = predict_constrained_demand(data, pred_df)
opt_data = build_optimization_data(data, pred_df, constrained_df)

results = {}

# === 基线方案 (120万) ===
print("=== 基线方案: 预算120万 ===")
ga_base, _ = genetic_algorithm(opt_data, budget=1200000, pop_size=80, generations=150)
base_plan, _ = local_search(opt_data, ga_base, budget=1200000, iterations=300)
base_result = compute_service_coverage(opt_data, base_plan)
base_cost = sum(data['station_costs'][base_plan[s]['size']]['construction_cost'] for s in base_plan)
year5 = pred_df[pred_df["year"] == 5]
total_elderly_base = int(year5["total"].sum())
print(f"站点数={len(base_plan)}, 成本={base_cost/10000:.1f}万, 覆盖率={base_result['coverage_rate']:.4f}, 满意度={base_result['avg_satisfaction']:.4f}, 总老年人口={total_elderly_base}")
for c in sorted(base_result['satisfaction_scores'].keys()):
    ss = base_result['satisfaction_scores'][c]
    s = base_result['assignments'][c]
    cap = data['station_costs'][base_plan[s]['size']]['max_daily_capacity']
    load = base_result['station_load'].get(s, 0)
    print(f"  {c}->{s}: S={ss['total']:.4f} (S1={ss['components']['s1']:.2f}, S2={ss['components']['s2']:.2f}, 利用率{load/cap*100:.1f}%)")

results['baseline'] = {
    'num_stations': len(base_plan),
    'total_cost': base_cost,
    'coverage_rate': round(base_result['coverage_rate'], 4),
    'avg_satisfaction': round(base_result['avg_satisfaction'], 4),
    'total_elderly': total_elderly_base,
    'stations': {s: {'size': base_plan[s]['size'], 'load': base_result['station_load'].get(s, 0),
                     'capacity': data['station_costs'][base_plan[s]['size']]['max_daily_capacity']}
                 for s in base_plan}
}

# === 情景1: 高增长 ===
print("\n=== 情景1: 高增长 (alpha=8%, p1=0.055, p2=0.095) ===")
data1 = load_all()
data1["transition"]["p_self_to_semi"] = 0.055
data1["transition"]["p_semi_to_disabled"] = 0.095
pred_df1, _ = predict_elderly_population(data1)
constrained_df1 = predict_constrained_demand(data1, pred_df1)
opt_data1 = build_optimization_data(data1, pred_df1, constrained_df1)
ga1, _ = genetic_algorithm(opt_data1, budget=1200000, pop_size=80, generations=150)
sc1_plan, _ = local_search(opt_data1, ga1, budget=1200000, iterations=300)
sc1_result = compute_service_coverage(opt_data1, sc1_plan)
sc1_cost = sum(data1['station_costs'][sc1_plan[s]['size']]['construction_cost'] for s in sc1_plan)
total_elderly1 = int(pred_df1[pred_df1["year"] == 5]["total"].sum())
print(f"站点数={len(sc1_plan)}, 成本={sc1_cost/10000:.1f}万, 覆盖率={sc1_result['coverage_rate']:.4f}, 满意度={sc1_result['avg_satisfaction']:.4f}, 总老年人口={total_elderly1}")
for c in sorted(sc1_result['satisfaction_scores'].keys()):
    ss = sc1_result['satisfaction_scores'][c]
    s = sc1_result['assignments'][c]
    cap = data1['station_costs'][sc1_plan[s]['size']]['max_daily_capacity']
    load = sc1_result['station_load'].get(s, 0)
    print(f"  {c}->{s}: S={ss['total']:.4f} (利用率{load/cap*100:.1f}%)")
results['scenario1'] = {
    'num_stations': len(sc1_plan),
    'total_cost': sc1_cost,
    'coverage_rate': round(sc1_result['coverage_rate'], 4),
    'avg_satisfaction': round(sc1_result['avg_satisfaction'], 4),
    'total_elderly': total_elderly1
}

# === 情景2: 成本上升 ===
print("\n=== 情景2: 成本上升 (+20%管理成本) ===")
data2 = load_all()
for size in data2['station_costs']:
    data2['station_costs'][size]['daily_mgmt_cost'] *= 1.20
pred_df2, _ = predict_elderly_population(data2)
constrained_df2 = predict_constrained_demand(data2, pred_df2)
opt_data2 = build_optimization_data(data2, pred_df2, constrained_df2)
ga2, _ = genetic_algorithm(opt_data2, budget=1200000, pop_size=80, generations=150)
sc2_plan, _ = local_search(opt_data2, ga2, budget=1200000, iterations=300)
sc2_result = compute_service_coverage(opt_data2, sc2_plan)
sc2_cost = sum(data2['station_costs'][sc2_plan[s]['size']]['construction_cost'] for s in sc2_plan)
total_elderly2 = int(pred_df2[pred_df2["year"] == 5]["total"].sum())
print(f"站点数={len(sc2_plan)}, 成本={sc2_cost/10000:.1f}万, 覆盖率={sc2_result['coverage_rate']:.4f}, 满意度={sc2_result['avg_satisfaction']:.4f}, 总老年人口={total_elderly2}")
results['scenario2'] = {
    'num_stations': len(sc2_plan),
    'total_cost': sc2_cost,
    'coverage_rate': round(sc2_result['coverage_rate'], 4),
    'avg_satisfaction': round(sc2_result['avg_satisfaction'], 4),
    'total_elderly': total_elderly2
}

# === 情景3: 预算增加 ===
print("\n=== 情景3: 预算增加 (140万) ===")
data3 = load_all()
pred_df3, _ = predict_elderly_population(data3)
constrained_df3 = predict_constrained_demand(data3, pred_df3)
opt_data3 = build_optimization_data(data3, pred_df3, constrained_df3)
ga3, _ = genetic_algorithm(opt_data3, budget=1400000, pop_size=80, generations=150)
sc3_plan, _ = local_search(opt_data3, ga3, budget=1400000, iterations=300)
sc3_result = compute_service_coverage(opt_data3, sc3_plan)
sc3_cost = sum(data3['station_costs'][sc3_plan[s]['size']]['construction_cost'] for s in sc3_plan)
total_elderly3 = int(pred_df3[pred_df3["year"] == 5]["total"].sum())
print(f"站点数={len(sc3_plan)}, 成本={sc3_cost/10000:.1f}万, 覆盖率={sc3_result['coverage_rate']:.4f}, 满意度={sc3_result['avg_satisfaction']:.4f}, 总老年人口={total_elderly3}")
for s in sorted(sc3_plan.keys()):
    cap = data3['station_costs'][sc3_plan[s]['size']]['max_daily_capacity']
    load = sc3_result['station_load'].get(s, 0)
    covered = [c for c, st in sc3_result['assignments'].items() if st == s]
    print(f"  站点{s}: {sc3_plan[s]['size']}, 负载={load:.0f}/{cap} ({load/cap*100:.1f}%), 覆盖={covered}")
for c in sorted(sc3_result['satisfaction_scores'].keys()):
    ss = sc3_result['satisfaction_scores'][c]
    print(f"  {c}: S={ss['total']:.4f} (S1={ss['components']['s1']:.2f}, S2={ss['components']['s2']:.2f})")
results['scenario3'] = {
    'num_stations': len(sc3_plan),
    'total_cost': sc3_cost,
    'coverage_rate': round(sc3_result['coverage_rate'], 4),
    'avg_satisfaction': round(sc3_result['avg_satisfaction'], 4),
    'total_elderly': total_elderly3,
    'stations': {s: {'size': sc3_plan[s]['size'], 'load': sc3_result['station_load'].get(s, 0),
                     'capacity': data3['station_costs'][sc3_plan[s]['size']]['max_daily_capacity']}
                 for s in sc3_plan}
}

# === 情景4: 综合 ===
print("\n=== 情景4: 综合 (高增长+高成本+高预算) ===")
data4 = load_all()
data4["transition"]["p_self_to_semi"] = 0.055
data4["transition"]["p_semi_to_disabled"] = 0.095
for size in data4['station_costs']:
    data4['station_costs'][size]['daily_mgmt_cost'] *= 1.20
pred_df4, _ = predict_elderly_population(data4)
constrained_df4 = predict_constrained_demand(data4, pred_df4)
opt_data4 = build_optimization_data(data4, pred_df4, constrained_df4)
ga4, _ = genetic_algorithm(opt_data4, budget=1400000, pop_size=80, generations=150)
sc4_plan, _ = local_search(opt_data4, ga4, budget=1400000, iterations=300)
sc4_result = compute_service_coverage(opt_data4, sc4_plan)
sc4_cost = sum(data4['station_costs'][sc4_plan[s]['size']]['construction_cost'] for s in sc4_plan)
total_elderly4 = int(pred_df4[pred_df4["year"] == 5]["total"].sum())
print(f"站点数={len(sc4_plan)}, 成本={sc4_cost/10000:.1f}万, 覆盖率={sc4_result['coverage_rate']:.4f}, 满意度={sc4_result['avg_satisfaction']:.4f}, 总老年人口={total_elderly4}")
for c in sorted(sc4_result['satisfaction_scores'].keys()):
    ss = sc4_result['satisfaction_scores'][c]
    print(f"  {c}: S={ss['total']:.4f} (S1={ss['components']['s1']:.2f}, S2={ss['components']['s2']:.2f})")
results['scenario4'] = {
    'num_stations': len(sc4_plan),
    'total_cost': sc4_cost,
    'coverage_rate': round(sc4_result['coverage_rate'], 4),
    'avg_satisfaction': round(sc4_result['avg_satisfaction'], 4),
    'total_elderly': total_elderly4
}

# === 汇总 ===
print("\n" + "=" * 60)
print("汇总对比")
print("=" * 60)
print(f"{'情景':<20} {'站点数':<8} {'成本(万)':<10} {'覆盖率':<10} {'满意度':<10} {'老年人口':<10}")
for name, r in [('基线方案', results['baseline']), ('情景1:高增长', results['scenario1']),
                 ('情景2:成本上升', results['scenario2']), ('情景3:预算增加', results['scenario3']),
                 ('情景4:综合', results['scenario4'])]:
    print(f"{name:<20} {r['num_stations']:<8} {r['total_cost']/10000:<10.1f} {r['coverage_rate']:<10.4f} {r['avg_satisfaction']:<10.4f} {r['total_elderly']:<10}")

# 保存结果
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RESULTS_DIR = os.path.join(_PROJECT_ROOT, "paper_output", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "q4_verified_results.json"), "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\n结果已保存到 paper_output/results/q4_verified_results.json")
