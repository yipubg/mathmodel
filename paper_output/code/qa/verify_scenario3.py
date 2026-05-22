"""
验证情景3满意度（预算140万）
使用完整GA参数，并同时报告增量S2和最终S2两种计算方式的结果
"""
import sys, os, json, copy, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
random.seed(42)
np.random.seed(42)

from data_processing.load_data import load_all, compute_s1_score, compute_s2_score, compute_s3_score
from modeling.q1_population_prediction import predict_elderly_population, predict_constrained_demand
from modeling.q2_station_location import (build_optimization_data, compute_service_coverage,
                                          genetic_algorithm, local_search)

data = load_all()
pred_df, _ = predict_elderly_population(data)
constrained_df = predict_constrained_demand(data, pred_df)
opt_data = build_optimization_data(data, pred_df, constrained_df)

# 先运行基线（120万预算，完整参数）
print("=== 基线方案: 预算120万 (pop=80, gen=150, ls=300) ===")
ga_base, _ = genetic_algorithm(opt_data, budget=1200000, pop_size=80, generations=150)
base_plan, _ = local_search(opt_data, ga_base, budget=1200000, iterations=300)
base_result = compute_service_coverage(opt_data, base_plan)
base_cost = sum(data['station_costs'][base_plan[s]['size']]['construction_cost'] for s in base_plan)
print(f"站点数: {len(base_plan)}, 总成本: {base_cost/10000:.1f}万")
print(f"覆盖率: {base_result['coverage_rate']:.4f}, 满意度: {base_result['avg_satisfaction']:.4f}")
for s in sorted(base_plan.keys()):
    cap = data['station_costs'][base_plan[s]['size']]['max_daily_capacity']
    load = base_result['station_load'].get(s, 0)
    covered = [c for c, st in base_result['assignments'].items() if st == s]
    print(f"  站点{s}: {base_plan[s]['size']}, 负载={load:.0f}/{cap} ({load/cap*100:.1f}%), 覆盖={covered}")

# 对基线方案用最终利用率重新计算S2
print("\n基线方案 - 最终利用率S2重算:")
for s in sorted(base_plan.keys()):
    cap = data['station_costs'][base_plan[s]['size']]['max_daily_capacity']
    load = base_result['station_load'].get(s, 0)
    final_load_rate = load / cap if cap > 0 else 0
    s2_final = compute_s2_score(final_load_rate)
    print(f"  站点{s}: 最终负载率={final_load_rate:.3f}, S2_final={s2_final:.2f}")

# 情景3: 预算140万
print("\n=== 情景3: 预算140万 (pop=80, gen=150, ls=300) ===")
ga3, _ = genetic_algorithm(opt_data, budget=1400000, pop_size=80, generations=150)
sc3_plan, _ = local_search(opt_data, ga3, budget=1400000, iterations=300)
sc3_result = compute_service_coverage(opt_data, sc3_plan)
sc3_cost = sum(data['station_costs'][sc3_plan[s]['size']]['construction_cost'] for s in sc3_plan)
print(f"站点数: {len(sc3_plan)}, 总成本: {sc3_cost/10000:.1f}万")
print(f"覆盖率: {sc3_result['coverage_rate']:.4f}, 满意度(增量S2): {sc3_result['avg_satisfaction']:.4f}")
for s in sorted(sc3_plan.keys()):
    cap = data['station_costs'][sc3_plan[s]['size']]['max_daily_capacity']
    load = sc3_result['station_load'].get(s, 0)
    covered = [c for c, st in sc3_result['assignments'].items() if st == s]
    print(f"  站点{s}: {sc3_plan[s]['size']}, 负载={load:.0f}/{cap} ({load/cap*100:.1f}%), 覆盖={covered}")

# 对情景3用最终利用率重新计算满意度
print("\n情景3 - 最终利用率S2重算:")
final_satisfactions = {}
for c in sorted(sc3_result['assignments'].keys()):
    station = sc3_result['assignments'][c]
    d = opt_data['dist_matrix'][c][station]
    s1 = compute_s1_score(d)
    # 使用最终负载率计算S2
    cap = data['station_costs'][sc3_plan[station]['size']]['max_daily_capacity']
    load = sc3_result['station_load'].get(station, 0)
    final_load_rate = load / cap if cap > 0 else 0
    s2 = compute_s2_score(final_load_rate)
    s3 = 1.0  # 标准价格
    total = 0.2 * s1 + 0.3 * s2 + 0.5 * s3
    final_satisfactions[c] = {'station': station, 'dist': d, 's1': s1, 's2': s2, 's3': s3, 'total': total, 'load_rate': final_load_rate}
    print(f"  {c}->{station}: dist={d}m, S1={s1:.2f}, S2={s2:.2f}(利用率{final_load_rate:.1%}), S3={s3:.2f}, 综合={total:.4f}")

avg_final_sat = np.mean([v['total'] for v in final_satisfactions.values()])
print(f"\n最终利用率法平均满意度: {avg_final_sat:.4f}")
print(f"增量法平均满意度: {sc3_result['avg_satisfaction']:.4f}")
