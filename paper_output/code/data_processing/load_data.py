"""
数据加载与预处理模块
加载附件1-5的所有数据，清洗并整理为标准格式供建模使用
"""
import pandas as pd
import numpy as np
import json
import os

# 脚本位于 paper_output/code/data_processing/load_data.py
# 项目根目录向上4级
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PROBLEM_DIR = os.path.join(BASE_DIR, "problem_files")
OUTPUT_DIR = os.path.join(BASE_DIR, "paper_output")
DATA_CLEANED = os.path.join(OUTPUT_DIR, "data_cleaned")


def load_attachment1():
    """加载附件1：小区基础数据（人口与老人结构、转移概率）"""
    fpath = os.path.join(PROBLEM_DIR, "附件1：小区基础数据.xlsx")

    # Sheet 1: 人口与老人结构
    df_pop = pd.read_excel(fpath, sheet_name="人口与老人结构", header=None)
    communities = []
    for i in range(2, 12):  # rows 2-11 (0-indexed)
        row = df_pop.iloc[i]
        communities.append({
            "community": str(row[0]).strip(),
            "total_pop": int(row[1]),
            "elderly_total": int(row[2]),
            "self_care": int(row[3]),      # 自理
            "semi_disabled": int(row[4]),   # 半失能
            "disabled": int(row[5]),        # 失能
            "monthly_income": int(row[6])   # 人均月收入(元)
        })

    # Sheet 2: 转移概率
    df_trans = pd.read_excel(fpath, sheet_name="转移概率", header=None)
    p_self_to_semi = float(df_trans.iloc[2, 1])   # 自理→半失能: 0.045
    p_semi_to_dis = float(df_trans.iloc[3, 1])     # 半失能→失能: 0.1

    df_pop_out = pd.DataFrame(communities)
    df_pop_out.to_csv(os.path.join(DATA_CLEANED, "population.csv"), index=False)

    transition = {"p_self_to_semi": p_self_to_semi, "p_semi_to_disabled": p_semi_to_dis}
    with open(os.path.join(DATA_CLEANED, "transition_prob.json"), "w") as f:
        json.dump(transition, f, indent=2)

    return df_pop_out, transition


def load_attachment2():
    """加载附件2：服务需求数据"""
    fpath = os.path.join(PROBLEM_DIR, "附件2：服务需求数据.xlsx")

    # Sheet 1: 每位老人月均服务需求次数
    df_demand = pd.read_excel(fpath, sheet_name="每位老人月均服务需求次数", header=None)
    services = ["助餐", "日间照料", "上门护理", "康复理疗", "助浴", "紧急救助"]
    demand_data = {}
    for i in range(2, 8):  # rows 2-7
        row = df_demand.iloc[i]
        sname = str(row[0]).strip()
        demand_data[sname] = {
            "self_care": float(row[1]),
            "semi_disabled": float(row[2]),
            "disabled": float(row[3])
        }

    # Sheet 2: 服务营收及支出
    df_revenue = pd.read_excel(fpath, sheet_name="服务营收及支出", header=None)
    revenue_data = {}
    for i in range(2, 8):
        row = df_revenue.iloc[i]
        sname = str(row[0]).strip()
        rev_str = str(row[1]).strip()
        # 紧急救助营收为0（免费）
        if "免费" in rev_str or rev_str == "0" or rev_str == "0.0":
            revenue = 0
        else:
            revenue = float(rev_str)
        revenue_data[sname] = {
            "revenue_per_time": revenue,
            "cost_per_time": float(row[2])
        }

    # Sheet 3: 月服务消费上限
    df_cap = pd.read_excel(fpath, sheet_name="月服务消费上限", header=None)
    cap_data = {}
    for i in range(1, 4):
        row = df_cap.iloc[i]
        cat = str(row[0]).strip()
        cap_str = str(row[1]).strip()
        cap_val = float(cap_str.replace("≤", "").replace("%", "").strip()) / 100
        cap_data[cat] = cap_val

    demand_df = pd.DataFrame([
        {"service": s, **d} for s, d in demand_data.items()
    ])
    demand_df.to_csv(os.path.join(DATA_CLEANED, "service_demand.csv"), index=False)

    revenue_df = pd.DataFrame([
        {"service": s, **d} for s, d in revenue_data.items()
    ])
    revenue_df.to_csv(os.path.join(DATA_CLEANED, "service_revenue.csv"), index=False)

    with open(os.path.join(DATA_CLEANED, "consumption_cap.json"), "w") as f:
        json.dump(cap_data, f, indent=2)

    return demand_data, revenue_data, cap_data


def load_attachment3():
    """加载附件3：服务站建设与运营成本"""
    fpath = os.path.join(PROBLEM_DIR, "附件3：服务站建设与运营成本.xlsx")
    df = pd.read_excel(fpath, sheet_name="服务站建设与运营成本", header=None)

    station_costs = {}
    for i in range(2, 5):
        row = df.iloc[i]
        size = str(row[0]).strip()
        station_costs[size] = {
            "construction_cost": float(row[1]) * 10000,  # 万元→元
            "daily_mgmt_cost": float(row[2]),
            "max_daily_capacity": int(row[3])
        }

    # 说明：投资按20年等额折旧分摊
    with open(os.path.join(DATA_CLEANED, "station_costs.json"), "w") as f:
        json.dump(station_costs, f, indent=2, ensure_ascii=False)

    return station_costs


def load_attachment4():
    """加载附件4：小区间距离矩阵"""
    fpath = os.path.join(PROBLEM_DIR, "附件4：小区间距离矩阵.xlsx")
    df = pd.read_excel(fpath, sheet_name="小区间距离矩阵", header=None)

    communities = []
    for j in range(1, 11):
        communities.append(str(df.iloc[1, j]).strip())

    dist_matrix = {}
    for i in range(2, 12):
        src = str(df.iloc[i, 0]).strip()
        dist_matrix[src] = {}
        for j in range(1, 11):
            dst = str(df.iloc[1, j]).strip()
            dist_matrix[src][dst] = float(df.iloc[i, j])

    dist_df = pd.DataFrame(dist_matrix).T
    dist_df.to_csv(os.path.join(DATA_CLEANED, "distance_matrix.csv"))

    return dist_matrix, communities


def load_attachment5():
    """加载附件5：满意度评分规则"""
    fpath = os.path.join(PROBLEM_DIR, "附件5：满意度评分规则.xlsx")
    df = pd.read_excel(fpath, sheet_name="满意度评分规则", header=None)

    # S1 距离满意度
    s1_rules = [
        {"max_dist": 300, "score": 1.00},
        {"max_dist": 500, "score": 0.90},
        {"max_dist": 650, "score": 0.75},
        {"max_dist": 1000, "score": 0.60},
        {"max_dist": float("inf"), "score": 0.60}  # >1000m
    ]

    # S2 服务响应满意度 (基于负载率)
    s2_rules = [
        {"max_load_rate": 0.60, "score": 1.00},
        {"max_load_rate": 0.75, "score": 0.93},
        {"max_load_rate": 0.85, "score": 0.85},
        {"max_load_rate": 0.95, "score": 0.72},
        {"max_load_rate": 1.00, "score": 0.60},
        {"max_load_rate": float("inf"), "score": 0.50},
    ]

    # S3 价格满意度
    s3_rules = [
        {"max_premium": 0.0, "score": 1.00},    # 平价
        {"max_premium": 0.10, "score": 0.90},    # 微溢价≤10%
        {"max_premium": 0.20, "score": 0.75},    # 中溢价10-20%
        {"max_premium": float("inf"), "score": 0.60},  # 高溢价>20%
    ]

    satisfaction = {
        "formula": "S = 0.2*S1 + 0.3*S2 + 0.5*S3",
        "weights": {"w1": 0.2, "w2": 0.3, "w3": 0.5},
        "s1_distance": s1_rules,
        "s2_load_response": s2_rules,
        "s3_price": s3_rules
    }

    with open(os.path.join(DATA_CLEANED, "satisfaction_rules.json"), "w") as f:
        json.dump(satisfaction, f, indent=2, ensure_ascii=False)

    return satisfaction


def load_all():
    """加载所有附件数据"""
    os.makedirs(DATA_CLEANED, exist_ok=True)

    print("加载附件1：小区基础数据...")
    pop_df, transition = load_attachment1()

    print("加载附件2：服务需求数据...")
    demand_data, revenue_data, cap_data = load_attachment2()

    print("加载附件3：服务站成本...")
    station_costs = load_attachment3()

    print("加载附件4：距离矩阵...")
    dist_matrix, communities = load_attachment4()

    print("加载附件5：满意度规则...")
    satisfaction = load_attachment5()

    data = {
        "population": pop_df,
        "transition": transition,
        "demand": demand_data,
        "revenue": revenue_data,
        "consumption_cap": cap_data,
        "station_costs": station_costs,
        "distance_matrix": dist_matrix,
        "communities": communities,
        "satisfaction": satisfaction
    }

    print("所有数据加载完成！")
    return data


def compute_s1_score(distance):
    """根据距离计算S1满意度"""
    if distance <= 300:
        return 1.00
    elif distance <= 500:
        return 0.90
    elif distance <= 650:
        return 0.75
    elif distance <= 1000:
        return 0.60
    else:
        return 0.0  # 超出有效范围


def compute_s2_score(load_rate):
    """根据负载率计算S2满意度"""
    if load_rate <= 0.60:
        return 1.00
    elif load_rate <= 0.75:
        return 0.93
    elif load_rate <= 0.85:
        return 0.85
    elif load_rate <= 0.95:
        return 0.72
    elif load_rate <= 1.00:
        return 0.60
    else:
        return 0.50


def compute_s3_score(price, base_price):
    """根据价格溢价计算S3满意度"""
    if base_price == 0:
        return 1.00
    premium = (price - base_price) / base_price
    if premium <= 0:
        return 1.00
    elif premium <= 0.10:
        return 0.90
    elif premium <= 0.20:
        return 0.75
    else:
        return 0.60


def compute_total_satisfaction(distance, load_rate, price, base_price):
    """计算综合满意度 S = 0.2*S1 + 0.3*S2 + 0.5*S3"""
    s1 = compute_s1_score(distance)
    s2 = compute_s2_score(load_rate)
    s3 = compute_s3_score(price, base_price)
    return 0.2 * s1 + 0.3 * s2 + 0.5 * s3, {"s1": s1, "s2": s2, "s3": s3}


if __name__ == "__main__":
    data = load_all()
    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            print(f"\n{k}:\n{v}")
        elif isinstance(v, dict):
            print(f"\n{k}: {json.dumps(v, indent=2, ensure_ascii=False)[:500]}")
