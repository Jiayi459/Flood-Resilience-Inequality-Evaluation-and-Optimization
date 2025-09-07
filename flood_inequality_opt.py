import os
proj_data_path = "/opt/homebrew/opt/proj/share/proj"
if os.path.exists(proj_data_path):
    os.environ['PROJ_DATA'] = proj_data_path

import pandas as pd
import geopandas as gpd
import fiona
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pulp
from shapely import wkt, geometry
from shapely.strtree import STRtree
from shapely.geometry import Point, Polygon
from shapely.geometry import box
from shapely.geometry import shape
from shapely.wkt import loads as wkt_loads

# 读取房价GPKG字段
gpkg_path = os.path.join(os.path.dirname(__file__), 'shanghai_communities_housing_prices_grids_res7.gpkg')
with fiona.open(gpkg_path, layer=None) as src:
    print('GPKG字段:', src.schema['properties'])
    print("HEX CRS:", src.crs)
    price_data = []
    hex_geoms = []
    hex_ids = []
    for feat in src:
        price_data.append({**feat['properties']})
        geom = shape(feat['geometry']) 
        hex_geoms.append(geom)
        hex_ids.append(str(feat['properties']['hex_id']))
price_df = pd.DataFrame(price_data)

# 构建空间索引
hex_tree = STRtree(hex_geoms)
hex_id_map = {id(geom): hex_id for geom, hex_id in zip(hex_geoms, hex_ids)}

# 读取建筑物洪水分析CSV
flood_cols = ['id', 'Height', 'building_id', 'flood_depth_m', 'geometry']
flood_csv_path = os.path.join(os.path.dirname(__file__), 'buildings_flood_depth_analysis.csv')
flood_iter = pd.read_csv(flood_csv_path, usecols=flood_cols, chunksize=500000)
flood_df = pd.concat(flood_iter, ignore_index=True)

# 过滤无geometry的行
flood_df = flood_df.dropna(subset=['geometry'])

# 计算建筑物重心
flood_df['centroid'] = flood_df['geometry'].apply(lambda wkt: wkt_loads(wkt).centroid)
centroids = flood_df['centroid'].dropna()
centroid_bounds = [pt.bounds for pt in centroids]
centroid_df = pd.DataFrame(centroid_bounds, columns=['minx', 'miny', 'maxx', 'maxy'])
print("Centroid bounds summary:")
print(centroid_df.describe())

# 构建 hexagon GeoDataFrame（带 CRS）
hex_gdf = gpd.GeoDataFrame(price_df, geometry=hex_geoms, crs='EPSG:4326')

# 构建 flood GeoDataFrame（建筑中心点）
flood_df = flood_df.dropna(subset=['geometry'])
flood_df['geometry'] = flood_df['geometry'].apply(wkt_loads)
flood_df['centroid'] = flood_df['geometry'].apply(lambda g: g.centroid)

flood_gdf = gpd.GeoDataFrame(flood_df, geometry='centroid', crs='EPSG:4326')

# 执行空间连接，获取每个 centroid 所在 hex 的 hex_id
flood_with_hex = gpd.sjoin(flood_gdf, hex_gdf[['hex_id', 'geometry']], how='left', predicate='within')

# 把匹配后的 hex_id 放回原始 DataFrame
flood_df['hex_id'] = flood_with_hex['hex_id'].values

# 统计每个hex_id的总flood volume（高度*1，假设面积未知）
flood_df['flood_volume'] = flood_df['flood_depth_m'].fillna(0)
flood_by_hex = flood_df.groupby('hex_id')['flood_volume'].sum().reset_index()

# 合并
price_df['hex_id'] = price_df['hex_id'].astype(str)
merged = price_df.merge(flood_by_hex, on='hex_id', how='left')
merged['flood_volume'] = merged['flood_volume'].fillna(0)

# 计算财富代理
merged['wealth'] = merged['avg_price'] * merged['num_points']

# --- 财富洛伦兹曲线计算 ---
# 按财富排序
merged_wealth = merged.sort_values('wealth')
merged_wealth['cum_pop'] = merged_wealth['num_points'].cumsum()
merged_wealth['cum_pop_prop'] = merged_wealth['cum_pop'] / merged_wealth['num_points'].sum()
merged_wealth['cum_wealth'] = merged_wealth['wealth'].cumsum()
merged_wealth['cum_wealth_prop'] = merged_wealth['cum_wealth'] / merged_wealth['wealth'].sum()

x_wealth = merged_wealth['cum_pop_prop'].values
y_wealth = merged_wealth['cum_wealth_prop'].values

# --- 洪水洛伦兹曲线计算 ---
merged_flood = merged_wealth.copy()   
merged_flood['cum_flood'] = merged_flood['flood_volume'].cumsum()
merged_flood['cum_flood_prop'] = merged_flood['cum_flood'] / merged_flood['flood_volume'].sum()

x_flood = merged_flood['cum_pop_prop'].values
y_flood = merged_flood['cum_flood_prop'].values

def plot_lorenz_curves(x_flood, y_flood, x_wealth, y_wealth):
    plt.figure(figsize=(8, 8))
    
    # 准备数据
    x_flood = np.insert(x_flood, 0, 0)
    y_flood = np.insert(y_flood, 0, 0)
    x_wealth = np.insert(x_wealth, 0, 0)
    y_wealth = np.insert(y_wealth, 0, 0)

    # 绘制曲线
    plt.plot(x_flood, y_flood, drawstyle='steps-post', label='Lorenz Curve for Flood Depth', color='blue')
    plt.plot(x_wealth, y_wealth, drawstyle='steps-post', label='Lorenz Curve for Cumulative Wealth', color='red')
    plt.plot([0, 1], [0, 1], '--', color='gray', label='Perfect Equality')
    
    plt.xlabel("Cumulative Population (ranked by wealth)")
    plt.ylabel("Cumulative Share")
    plt.title("Lorenz Curves for Wealth and Flood Damage")
    plt.grid(True)
    plt.legend()
    plt.show()

def gini_coefficient(x, y):
    x = np.insert(x, 0, 0)
    y = np.insert(y, 0, 0)
    B = np.trapezoid(y, x)
    return 1 - 2 * B

plot_lorenz_curves(x_flood, y_flood, x_wealth, y_wealth)

print('洪水基尼系数:', gini_coefficient(x_flood, y_flood))
print('财富基尼系数:', gini_coefficient(x_wealth, y_wealth))

#原因分析
# -------------------------------
# 1. 相关性分析
# -------------------------------
corr = merged['avg_price'].corr(merged['flood_volume'])
print(f"avg_price 与 flood_volume 的相关系数: {corr:.3f}")

plt.figure(figsize=(6, 6))
sns.scatterplot(data=merged, x='avg_price', y='flood_volume', alpha=0.6)
plt.title(f"houseprice vs flood_damage\nrelative_coefficient = {corr:.3f}")
plt.xlabel("average_houseprice (avg_price)")
plt.ylabel("flood_damage (flood_volume)")
plt.grid(True)
plt.show()

# -------------------------------
# 2. 分组统计（按财富分组）
# -------------------------------
merged['wealth_quantile'] = pd.qcut(merged['wealth'], 5, labels=False)  # 分成5组
group_stats = merged.groupby('wealth_quantile')['flood_volume'].mean()

print("\nAverage flood damage by wealth quantile:")
print(group_stats)

plt.figure(figsize=(6, 4))
group_stats.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Average flood damage by wealth quantile")
plt.xlabel("Wealth quantile (from low to high)")
plt.ylabel("Average flood damage")
plt.show()

# -------------------------------
# 3. 空间可视化
# -------------------------------
hex_gdf = gpd.GeoDataFrame(merged, geometry=hex_geoms, crs='EPSG:4326')

fig, ax = plt.subplots(1, 1, figsize=(10, 8))
hex_gdf.plot(column='avg_price', cmap='coolwarm', legend=True, ax=ax, alpha=0.6)
hex_gdf.plot(column='flood_volume', cmap='Blues', legend=True, ax=ax, alpha=0.4)

plt.title("Shanghai: houseprice (bottom color) vs flood_damage (overlay)")
plt.axis("off")
plt.show()

# -------------------------------
# 4. 洪水损害 / 财富 的比率
# -------------------------------
# 计算比率
merged['flood_damage_per_wealth'] = merged['flood_volume'] / (merged['wealth'] + 1e-6)  # 避免除零

# 按财富分组（五等分）
merged['wealth_quantile'] = pd.qcut(merged['wealth'], 5, labels=False)

group_stats = merged.groupby('wealth_quantile')[['flood_volume', 'wealth', 'flood_damage_per_wealth']].mean()

print("\nAverage flood damage per unit wealth by wealth quantile:")
print(group_stats)

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# (1) 平均洪水损害 vs 财富分组
group_stats['flood_volume'].plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].set_title("Average flood damage by wealth quantile")
axes[0].set_xlabel("Wealth quantile (from low to high)")
axes[0].set_ylabel("Average flood damage")

# (2) 洪水损害/财富比率 vs 财富分组
group_stats['flood_damage_per_wealth'].plot(kind='bar', ax=axes[1], color='tomato', edgecolor='black')
axes[1].set_title("Average flood damage per unit wealth by wealth quantile")
axes[1].set_xlabel("Wealth quantile (from low to high)")
axes[1].set_ylabel("Average ratio")

plt.tight_layout()
plt.show()

# === 优化

# 假设你已有 merged（含每个 hex 当前 flood_volume, avg_price, num_points）
# 你需要补充一个“候选措施表” measures_df，示例列：
# hex_id, lid_area_m2_max, lid_cost_per_m2, lid_effect_per_m2, pipe_len_m_max, pipe_cost_per_m, pipe_effect_per_m
# 注意：effect 单位应与模型一致（比如对 flood_volume 的减少量）

# 基于真实 hex_id 批量生成默认 measures 参数（可按需调整规则）
base_m = merged[['hex_id', 'num_points', 'avg_price', 'flood_volume']].copy()

# --- 空间异质性因子（依据与解释见答复） ---
eps = 1e-9

def min_max_norm(s):
    return (s - s.min()) / (s.max() - s.min() + eps)

pop_norm = min_max_norm(base_m['num_points'])                 # 人口（负荷、需求）归一化
price_norm = min_max_norm(base_m['avg_price'])                 # 用房价代理地价/施工难度
flood_pc = base_m['flood_volume'] / (base_m['num_points'] + 1e-6)  # 人均洪灾强度
flood_pc_norm = min_max_norm(flood_pc)

# 上限：与人口规模近似相关，设置一个合理的阈值避免过大
base_m['lid_area_m2_max'] = (500 + 5*base_m['num_points']).clip(upper=10000)
base_m['pipe_len_m_max'] = (50 + 0.1*base_m['num_points']).clip(upper=500)

# 成本（随施工难度/地价提高）
base_m['lid_cost_per_m2'] = 300.0 * (1.0 + 0.8*price_norm)
base_m['pipe_cost_per_m'] = 2000.0 * (1.0 + 0.6*price_norm)

# 单位效果（随洪灾强度/排水薄弱提升）
# LID：在人均洪灾更严重处边际效果更高
base_m['lid_effect_per_m2'] = 0.8 * (1.0 + 0.7 * flood_pc_norm)
# Pipe：在人均洪灾与人口负荷高的地方更有效
drain_index = 0.6 * flood_pc_norm + 0.4 * pop_norm
base_m['pipe_effect_per_m'] = 5.0 * (1.0 + 1.2 * pop_norm)

# 仅保留 hex_id 与措施字段，避免与 merged 的 num_points/avg_price 产生重复列
measures_df = base_m[['hex_id', 'lid_area_m2_max', 'pipe_len_m_max', 'lid_cost_per_m2', 'pipe_cost_per_m', 'lid_effect_per_m2', 'pipe_effect_per_m']].copy()


# 1) 准备权重与排序（按收入代理：avg_price，从低到高）
merged = merged.copy()
merged['income_rank'] = merged['avg_price'].rank(method='first', ascending=True)
merged['income_quantile'] = pd.qcut(merged['income_rank'], 4, labels=['Q1','Q2','Q3','Q4'])  # 四分位

# 公平权重：给低收入更高权重（可调整）
w = {'Q1': 5.0, 'Q2': 2.0, 'Q3': 1.0, 'Q4': 0.2}
merged['fair_weight'] = merged['income_quantile'].map(w)

# 2) 合并成本-效果参数
df = merged.merge(measures_df, on='hex_id', how='left')
measures_cols = ['lid_area_m2_max', 'pipe_len_m_max', 'lid_cost_per_m2', 'pipe_cost_per_m', 'lid_effect_per_m2', 'pipe_effect_per_m']
df[measures_cols] = df[measures_cols].fillna(0.0)

# 3) 设定总预算（年化后）——同一 B 用于所有情景
B = 3.0e5  # 进一步收紧预算，强化三种情景差异

def solve_allocation(df, mode='efficient', alpha=0.5):
    """
    mode:
      - 'efficient' : maximize total effect (效率优先)
      - 'equity'    : maximize weighted effect by fair_weight (公平优先)
      - 'blended'   : maximize alpha*total + (1-alpha)*weighted
      - 'proportional': 按人口等比例分配，不用求解器
    """
    df = df.copy()

    if mode == 'proportional':
        # 简单等比例分配：各 hex 获得预算 B * (num_points / sum)
        total_people = df['num_points'].sum()
        df['budget_alloc'] = B * df['num_points'] / total_people
        # 在预算内按单位效果/成本贪心装填，并返回各措施的数量
        # 计算单位效果/成本
        df['lid_eff_per_cost'] = df['lid_effect_per_m2'] / df['lid_cost_per_m2'].replace(0,np.nan)
        df['pipe_eff_per_cost'] = df['pipe_effect_per_m'] / df['pipe_cost_per_m'].replace(0,np.nan)
        def allocate_row(row):
            budget = float(row['budget_alloc'])
            x_lid = 0.0
            y_pipe = 0.0
            eff = 0.0
            cost = 0.0
            # 构造两类的参数
            options = []
            if pd.notna(row['lid_eff_per_cost']) and row['lid_eff_per_cost'] > 0:
                options.append(('lid', row['lid_eff_per_cost']))
            if pd.notna(row['pipe_eff_per_cost']) and row['pipe_eff_per_cost'] > 0:
                options.append(('pipe', row['pipe_eff_per_cost']))
            # 按效益/成本从高到低排序
            options.sort(key=lambda t: t[1], reverse=True)
            for kind, _ in options:
                if kind == 'lid':
                    max_qty = float(row['lid_area_m2_max'])
                    unit_cost = float(row['lid_cost_per_m2'])
                    unit_eff  = float(row['lid_effect_per_m2'])
                    if unit_cost > 0 and max_qty > 0 and budget > 0:
                        qty = min(max_qty, budget / unit_cost)
                        x_lid += qty
                        eff   += qty * unit_eff
                        spent  = qty * unit_cost
                        cost  += spent
                        budget = max(0.0, budget - spent)
                else:  # pipe
                    max_qty = float(row['pipe_len_m_max'])
                    unit_cost = float(row['pipe_cost_per_m'])
                    unit_eff  = float(row['pipe_effect_per_m'])
                    if unit_cost > 0 and max_qty > 0 and budget > 0:
                        qty = min(max_qty, budget / unit_cost)
                        y_pipe += qty
                        eff    += qty * unit_eff
                        spent   = qty * unit_cost
                        cost   += spent
                        budget  = max(0.0, budget - spent)
            return pd.Series({'x_lid': x_lid, 'y_pipe': y_pipe, 'alloc_cost': cost, 'alloc_effect': eff})
        df[['x_lid','y_pipe','alloc_cost','alloc_effect']] = df.apply(allocate_row, axis=1)
        return df

    # 用线性规划：决策变量为 LID 面积 x_i 和 管网长度 y_i
    prob = pulp.LpProblem("Budgeted_Allocation", pulp.LpMaximize)

    x = {i: pulp.LpVariable(f"x_{i}", lowBound=0, upBound=df.loc[i,'lid_area_m2_max']) for i in df.index}
    y = {i: pulp.LpVariable(f"y_{i}", lowBound=0, upBound=df.loc[i,'pipe_len_m_max']) for i in df.index}

    # 成本约束
    total_cost = pulp.lpSum( x[i]*df.loc[i,'lid_cost_per_m2'] + y[i]*df.loc[i,'pipe_cost_per_m'] for i in df.index )
    prob += (total_cost <= B)

    # 目标：不同情景
    total_effect = pulp.lpSum( x[i]*df.loc[i,'lid_effect_per_m2'] + y[i]*df.loc[i,'pipe_effect_per_m'] for i in df.index )
    weighted_effect = pulp.lpSum( (x[i]*df.loc[i,'lid_effect_per_m2'] + y[i]*df.loc[i,'pipe_effect_per_m']) * df.loc[i,'fair_weight'] for i in df.index )

    if mode == 'efficient':
        prob += total_effect
    elif mode == 'equity':
        # 强约束配额：Q1+Q2 至少占 70% 预算，Q1 至少占 40% 预算
        q1_mask = (df['income_quantile'] == 'Q1')
        q2_mask = (df['income_quantile'] == 'Q2')
        q1_idx = df.index[q1_mask]
        q1q2_idx = df.index[q1_mask | q2_mask]
        q1_cost = pulp.lpSum(x[i]*df.loc[i,'lid_cost_per_m2'] + y[i]*df.loc[i,'pipe_cost_per_m'] for i in q1_idx)
        q1q2_cost = pulp.lpSum(x[i]*df.loc[i,'lid_cost_per_m2'] + y[i]*df.loc[i,'pipe_cost_per_m'] for i in q1q2_idx)
        prob += (q1q2_cost >= 0.9 * B)
        prob += (q1_cost >= 0.6 * B)
        # 公平目标
        prob += weighted_effect
    elif mode == 'blended':
        prob += alpha*total_effect + (1-alpha)*weighted_effect
    else:
        raise ValueError("Unknown mode")

    # 求解
    _ = prob.solve(pulp.PULP_CBC_CMD(msg=False))

    # 回写结果
    df['x_lid']  = [x[i].value() for i in df.index]
    df['y_pipe'] = [y[i].value() for i in df.index]
    df['alloc_cost']   = df['x_lid']*df['lid_cost_per_m2'] + df['y_pipe']*df['pipe_cost_per_m']
    df['alloc_effect'] = df['x_lid']*df['lid_effect_per_m2'] + df['y_pipe']*df['pipe_effect_per_m']
    return df

# —— 求解三种情景，预算相同 B ——
sol_eff   = solve_allocation(df, mode='efficient')
sol_eq    = solve_allocation(df, mode='equity')
sol_prop  = solve_allocation(df, mode='proportional')

# 计算分配后的 flood_volume（= 原值 - 效果，不能小于0）
def apply_effect(merged_base, sol):
    out = merged_base[['hex_id','avg_price','num_points','flood_volume']].merge(
        sol[['hex_id','alloc_effect']], on='hex_id', how='left'
    ).fillna({'alloc_effect':0.0})
    out['flood_volume_new'] = (out['flood_volume'] - out['alloc_effect']).clip(lower=0)
    return out

res_eff  = apply_effect(merged, sol_eff)
res_eq   = apply_effect(merged, sol_eq)
res_prop = apply_effect(merged, sol_prop)

# ===== 诊断输出：预算使用率、上限饱和率、Q1..Q4 样本量、三方案差异 =====
print("\n=== Diagnostics ===")
# 预算使用率
for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
    total_cost = float(sol['alloc_cost'].sum()) if 'alloc_cost' in sol.columns else 0.0
    lid_cap = sol['lid_area_m2_max']
    pipe_cap = sol['pipe_len_m_max']
    x_lid = sol.get('x_lid', pd.Series(0, index=sol.index))
    y_pipe = sol.get('y_pipe', pd.Series(0, index=sol.index))
    # 饱和率（仅在上限>0的样本上统计）
    lid_mask = (lid_cap > 0)
    pipe_mask = (pipe_cap > 0)
    lid_sat = (np.isclose(x_lid[lid_mask], lid_cap[lid_mask], atol=1e-6)).mean() if lid_mask.any() else 0.0
    pipe_sat = (np.isclose(y_pipe[pipe_mask], pipe_cap[pipe_mask], atol=1e-6)).mean() if pipe_mask.any() else 0.0
    print(f"- {name}: budget_used={total_cost:,.0f} ({total_cost/B:.2%} of B), lid_sat_rate={lid_sat:.2%}, pipe_sat_rate={pipe_sat:.2%}")

# Q1..Q4 样本量
if 'income_quantile' in merged.columns:
    print("income_quantile counts:")
    print(merged['income_quantile'].value_counts().sort_index())

# 三方案在 alloc_effect 上的差异（合并在同 hex_id 上比较）
join_cols = ['hex_id', 'alloc_effect']
comp_eff_eq = sol_eff[join_cols].merge(sol_eq[join_cols], on='hex_id', suffixes=('_eff','_eq'))
comp_eff_prop = sol_eff[join_cols].merge(sol_prop[join_cols], on='hex_id', suffixes=('_eff','_prop'))
comp_eq_prop = sol_eq[join_cols].merge(sol_prop[join_cols], on='hex_id', suffixes=('_eq','_prop'))

def diff_stats(df, a, b):
    diff = (df[f'{a}'] - df[f'{b}']).abs()
    return float(diff.sum()), float(diff.max())

sum_d, max_d = diff_stats(comp_eff_eq, 'alloc_effect_eff', 'alloc_effect_eq')
print(f"Δ alloc_effect (efficient vs equity): sum={sum_d:,.2f}, max={max_d:,.2f}")
sum_d, max_d = diff_stats(comp_eff_prop, 'alloc_effect_eff', 'alloc_effect_prop')
print(f"Δ alloc_effect (efficient vs proportional): sum={sum_d:,.2f}, max={max_d:,.2f}")
sum_d, max_d = diff_stats(comp_eq_prop, 'alloc_effect_eq', 'alloc_effect_prop')
print(f"Δ alloc_effect (equity vs proportional): sum={sum_d:,.2f}, max={max_d:,.2f}")
# ===== 诊断输出结束 =====

# 额外诊断函数将在稍后定义后调用（避免在定义前调用）
# —— 用同一“按收入从低到高”的排序来画 Lorenz & 计算基尼 —— 
def lorenz_and_gini(df_res, value_col='flood_volume_new'):
    tmp = df_res.sort_values('avg_price').copy()

    # 每人分到多少灾害量
    tmp['val_per_cap'] = tmp[value_col] / tmp['num_points']

    # 展开成“按人分配”的权重累计
    total_people = tmp['num_points'].sum()
    total_value  = tmp[value_col].sum()

    # 累积人口比例
    tmp['cum_pop_prop'] = tmp['num_points'].cumsum() / total_people
    # 累积灾害比例 (注意要乘人口数)
    tmp['cum_val_prop'] = tmp.apply(lambda r: r['val_per_cap']*r['num_points'], axis=1).cumsum() / total_value

    # 拼接原点
    x = np.insert(tmp['cum_pop_prop'].to_numpy(), 0, 0.0)
    y = np.insert(tmp['cum_val_prop'].to_numpy(), 0, 0.0)

    # 积分
    B = np.trapezoid(y, x)   # <= 使用 trapezoid 以消除弃用警告
    gini = 1 - 2*B
    return x, y, gini


x_e, y_e, g_e = lorenz_and_gini(res_eff)
x_q, y_q, g_q = lorenz_and_gini(res_eq)
x_p, y_p, g_p = lorenz_and_gini(res_prop)

# 按收入排序的“集中指数”（Concentration Index）
print("集中指数（按收入排序）:")
print(f"  效率优先: {g_e:.3f}")
print(f"  公平优先: {g_q:.3f}")
print(f"  等比例  : {g_p:.3f}")

# 标准 Gini（按洪灾损失排序）
def lorenz_and_gini_by_value(df_res, value_col='flood_volume_new'):
    tmp = df_res.sort_values(value_col).copy()
    total_people = tmp['num_points'].sum()
    total_value  = tmp[value_col].sum()
    tmp['cum_pop_prop'] = tmp['num_points'].cumsum() / total_people
    tmp['cum_val_prop'] = tmp[value_col].cumsum() / total_value if total_value > 0 else 0.0
    x = np.insert(tmp['cum_pop_prop'].to_numpy(), 0, 0.0)
    y = np.insert(tmp['cum_val_prop'].to_numpy(), 0, 0.0)
    B = np.trapezoid(y, x)
    gini = 1 - 2*B
    return x, y, gini

x_e_std, y_e_std, g_e_std = lorenz_and_gini_by_value(res_eff)
x_q_std, y_q_std, g_q_std = lorenz_and_gini_by_value(res_eq)
x_p_std, y_p_std, g_p_std = lorenz_and_gini_by_value(res_prop)

print("标准 Gini（按洪灾损失排序）:")
print(f"  效率优先: {g_e_std:.3f}")
print(f"  公平优先: {g_q_std:.3f}")
print(f"  等比例  : {g_p_std:.3f}")

# 你也可以把“财富”曲线一并重画，用相同排序计算 wealth 的 Lorenz 来对比。

# --- flood_volume 应用优化结果 ---
def apply_effect(merged_base, sol):
    out = merged_base[['hex_id','avg_price','num_points','flood_volume']].merge(
        sol[['hex_id','alloc_effect']], on='hex_id', how='left'
    ).fillna({'alloc_effect':0.0})
    out['flood_volume_new'] = (out['flood_volume'] - out['alloc_effect']).clip(lower=0)
    return out


# --- Lorenz 曲线 & Gini ---
def lorenz_and_gini(df_res, value_col='flood_volume_new'):
    tmp = df_res.sort_values('avg_price').copy()

    # 按人口加权的累计份额
    total_people = tmp['num_points'].sum()
    total_value  = tmp[value_col].sum()

    # 每个人的平均灾害量
    tmp['total_val'] = tmp[value_col]   # 总灾害
    tmp['cum_pop_prop'] = tmp['num_points'].cumsum() / total_people
    tmp['cum_val_prop'] = tmp['total_val'].cumsum() / total_value if total_value > 0 else 0.0

    # 拼接原点
    x = np.insert(tmp['cum_pop_prop'].to_numpy(), 0, 0.0)
    y = np.insert(tmp['cum_val_prop'].to_numpy(), 0, 0.0)

    # Gini = 1 - 2B, B = 曲线下面积
    B = np.trapezoid(y, x)
    gini = 1 - 2*B
    return x, y, gini


# --- 运行三种情景 ---
res_eff  = apply_effect(merged, sol_eff)
res_eq   = apply_effect(merged, sol_eq)
res_prop = apply_effect(merged, sol_prop)

x_e, y_e, g_e = lorenz_and_gini(res_eff)
x_q, y_q, g_q = lorenz_and_gini(res_eq)
x_p, y_p, g_p = lorenz_and_gini(res_prop)

print(f"Gini(效率优先)  : {g_e:.3f}")
print(f"Gini(公平优先)  : {g_q:.3f}")
print(f"Gini(等比例)    : {g_p:.3f}")


# --- 绘图 ---
plt.figure(figsize=(7,6))
plt.plot(x_e, y_e, label=f"Efficient (G={g_e:.3f})", lw=2)
plt.plot(x_q, y_q, label=f"Equity (G={g_q:.3f})", lw=2)
plt.plot(x_p, y_p, label=f"Proportional (G={g_p:.3f})", lw=2)
 # 45°完全公平线
plt.plot([0,1],[0,1],'k--',label="Perfect Equality")

# 叠加 Wealth（在相同的收入排序下）
tmp_income_sorted = merged.sort_values('avg_price').copy()
total_people_ref = tmp_income_sorted['num_points'].sum()
total_wealth_ref = tmp_income_sorted['wealth'].sum()
x_w = np.insert((tmp_income_sorted['num_points'].cumsum() / total_people_ref).to_numpy(), 0, 0.0)
if total_wealth_ref > 0:
    y_w = np.insert((tmp_income_sorted['wealth'].cumsum() / total_wealth_ref).to_numpy(), 0, 0.0)
else:
    y_w = np.zeros_like(x_w)
plt.plot(x_w, y_w, label="Wealth (ref)", lw=2, ls='--', color='gray')

plt.xlabel("Cumulative Population Share")
plt.ylabel("Cumulative Flood Loss Share")
plt.title("Lorenz Curves of Flood Loss under Different Allocation Strategies")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("lorenz_allocation_comparison.png", dpi=200, bbox_inches='tight')
plt.close()
 
# --- 标准 Gini 曲线（按洪灾损失排序） ---
plt.figure(figsize=(7,6))
plt.plot(x_e_std, y_e_std, label=f"Efficient (Std G={g_e_std:.3f})", lw=2)
plt.plot(x_q_std, y_q_std, label=f"Equity (Std G={g_q_std:.3f})", lw=2)
plt.plot(x_p_std, y_p_std, label=f"Proportional (Std G={g_p_std:.3f})", lw=2)
plt.plot([0,1],[0,1],'k--',label="Perfect Equality")
plt.xlabel("Cumulative Population Share")
plt.ylabel("Cumulative Flood Loss Share")
plt.title("Standard Lorenz (sorted by flood loss)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("lorenz_standard_gini.png", dpi=200, bbox_inches='tight')
plt.close()



def extra_diagnostics(sol_eff, sol_eq, sol_prop, merged_base, tag="", topN=100):
    print(f"\n=== Extra diagnostics [{tag}] ===")
    def topN_set(sol, col, N):
        if col not in sol.columns:
            return set()
        sub = sol[['hex_id', col]].dropna().sort_values(col, ascending=False).head(N)
        return set(sub['hex_id'])
    def jaccard(a, b):
        u = a | b
        return (len(a & b) / len(u)) if len(u) > 0 else 0.0

    # Top-N overlap for alloc_cost & alloc_effect
    for metric in ['alloc_cost', 'alloc_effect']:
        A_e = topN_set(sol_eff, metric, topN)
        A_q = topN_set(sol_eq, metric, topN)
        A_p = topN_set(sol_prop, metric, topN)
        print(f"Top-{topN} overlap by {metric}:")
        print(f"  J(efficient, equity)      = {jaccard(A_e, A_q):.3f}")
        print(f"  J(efficient, proportional)= {jaccard(A_e, A_p):.3f}")
        print(f"  J(equity, proportional)   = {jaccard(A_q, A_p):.3f}")

    # Budget/Effect share by income quantile
    def shares_by_quantile(sol):
        # merge hex-level quantile info; also bring avg_price for fallback
        cols_to_merge = ['hex_id']
        if 'income_quantile' in merged_base.columns:
            cols_to_merge.append('income_quantile')
        if 'avg_price' in merged_base.columns:
            cols_to_merge.append('avg_price')
        tmp = sol.merge(merged_base[cols_to_merge], on='hex_id', how='left')

        # if income_quantile not present or all NaN, recompute from avg_price as fallback
        if ('income_quantile' not in tmp.columns) or tmp['income_quantile'].isna().all():
            if 'avg_price' in tmp.columns:
                rk = tmp['avg_price'].rank(method='first', ascending=True)
                try:
                    tmp['income_quantile'] = pd.qcut(rk, 4, labels=['Q1','Q2','Q3','Q4'])
                except Exception:
                    # fallback: assign all to Q4 if qcut fails due to low variance
                    tmp['income_quantile'] = 'Q4'
            else:
                tmp['income_quantile'] = 'Q4'

        tmp['lid_cost_alloc'] = tmp['x_lid'] * tmp['lid_cost_per_m2']
        tmp['pipe_cost_alloc'] = tmp['y_pipe'] * tmp['pipe_cost_per_m']
        tmp['lid_eff_alloc'] = tmp['x_lid'] * tmp['lid_effect_per_m2']
        tmp['pipe_eff_alloc'] = tmp['y_pipe'] * tmp['pipe_effect_per_m']
        g = tmp.groupby('income_quantile')[['alloc_cost','alloc_effect']].sum().fillna(0.0)
        g_all = g.sum()
        cost_share = (g['alloc_cost'] / (g_all['alloc_cost'] + 1e-9)).to_dict()
        eff_share  = (g['alloc_effect'] / (g_all['alloc_effect'] + 1e-9)).to_dict()
        # structure shares overall
        lid_cost_sum  = float(tmp['lid_cost_alloc'].sum())
        pipe_cost_sum = float(tmp['pipe_cost_alloc'].sum())
        lid_eff_sum   = float(tmp['lid_eff_alloc'].sum())
        pipe_eff_sum  = float(tmp['pipe_eff_alloc'].sum())
        struct_cost = {
            'LID_share_cost': lid_cost_sum / (lid_cost_sum + pipe_cost_sum + 1e-9),
            'PIPE_share_cost': pipe_cost_sum / (lid_cost_sum + pipe_cost_sum + 1e-9)
        }
        struct_eff = {
            'LID_share_effect': lid_eff_sum / (lid_eff_sum + pipe_eff_sum + 1e-9),
            'PIPE_share_effect': pipe_eff_sum / (lid_eff_sum + pipe_eff_sum + 1e-9)
        }
        return cost_share, eff_share, struct_cost, struct_eff

    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        cost_share, eff_share, struct_cost, struct_eff = shares_by_quantile(sol)
        print(f"- {name} | Budget share by quantile: { {k: round(v,3) for k,v in cost_share.items()} }")
        print(f"        | Effect share by quantile: { {k: round(v,3) for k,v in eff_share.items()} }")
        print(f"        | LID/PIPE cost share: { {k: round(v,3) for k,v in struct_cost.items()} }")
        print(f"        | LID/PIPE effect share: { {k: round(v,3) for k,v in struct_eff.items()} }")

    # --- Core inequality metric: Theil T (GE(1)) on per-capita residual risk and benefit ---
    eps_small = 1e-12
    def _merge_with_effect(sol):
        cols_base = ['hex_id','num_points','avg_price','flood_volume']
        tmp = merged_base[cols_base].copy()
        use_cols = ['hex_id','alloc_effect'] if 'alloc_effect' in sol.columns else ['hex_id']
        tmp = tmp.merge(sol[use_cols], on='hex_id', how='left')
        tmp['alloc_effect'] = tmp['alloc_effect'].fillna(0.0)
        tmp['flood_volume_new'] = (tmp['flood_volume'] - tmp['alloc_effect']).clip(lower=0.0)
        tmp['benefit_pc'] = tmp['alloc_effect'] / (tmp['num_points'] + 1e-9)
        tmp['residual_pc'] = tmp['flood_volume_new'] / (tmp['num_points'] + 1e-9)
        return tmp

    def _theil_T(values, weights):
        v = np.asarray(values, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (v >= 0) & (w > 0)
        if not np.any(mask):
            return 0.0
        v = v[mask]
        w = w[mask]
        mu = np.sum(w * v) / (np.sum(w) + eps_small)
        if mu <= 0:
            return 0.0
        z = v / (mu + eps_small)
        z = np.where(z <= 0, eps_small, z)
        T = np.sum(w * z * np.log(z + eps_small)) / (np.sum(w) + eps_small)
        return float(T)

    print("- Core fairness metric (Theil T on per-capita residual risk and benefit):")
    frontier_points = []  # (name, total_effect, TheilT_residual)
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        T_res = _theil_T(tmp['residual_pc'].to_numpy(), tmp['num_points'].to_numpy())
        T_ben = _theil_T(tmp['benefit_pc'].to_numpy(), tmp['num_points'].to_numpy())
        total_eff = float(sol['alloc_effect'].sum()) if 'alloc_effect' in sol.columns else float(tmp['alloc_effect'].sum())
        print(f"  {name}: TheilT(residual_pc)={T_res:.4f}, TheilT(benefit_pc)={T_ben:.4f}, total_effect={total_eff:,.1f}")
        frontier_points.append((name, total_eff, T_res))

    # Efficiency–Fairness frontier plot (per budget tag)
    try:
        plt.figure(figsize=(6.2,5.2))
        for name, teff, Tres in frontier_points:
            plt.scatter(teff, Tres, s=64, label=name)
            plt.annotate(name, (teff, Tres), textcoords='offset points', xytext=(6,6))
        plt.xlabel("Total Effect (sum of alloc_effect)")
        plt.ylabel("Fairness (Theil T of residual risk per capita)")
        plt.title(f"Efficiency–Fairness Frontier (tag={tag})")
        plt.grid(True, alpha=0.3)
        os.makedirs("opt_graph", exist_ok=True)
        out_path = os.path.join("opt_graph", f"eff_fair_frontier_TheilT_{tag}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"[Saved] {out_path}")
    except Exception as e:
        print(f"[Warn] Failed to save frontier plot: {e}")

    # --- Core metrics: Atkinson(ε=0.5/1/2), GE(0), Kakwani, Hoover, Palma ----
    def _safe_pos(x):
        x = np.asarray(x, dtype=float)
        return np.where(x > eps_small, x, eps_small)

    def _atkinson(values, weights, epsilon):
        v = _safe_pos(values)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0)
        v = v[mask]
        w = w[mask]
        w_sum = np.sum(w)
        mu = np.sum(w * v) / (w_sum + eps_small)
        if mu <= 0:
            return 0.0
        if abs(epsilon - 1.0) < 1e-9:
            # epsilon == 1: use geometric mean
            geo = np.exp(np.sum(w * np.log(v)) / (w_sum + eps_small))
            return float(1.0 - (geo / (mu + eps_small)))
        else:
            p = 1.0 - epsilon
            mean_power = (np.sum(w * (v ** p)) / (w_sum + eps_small)) ** (1.0 / p)
            return float(1.0 - (mean_power / (mu + eps_small)))

    def _ge0(values, weights):
        v = _safe_pos(values)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0)
        v = v[mask]
        w = w[mask]
        mu = np.sum(w * v) / (np.sum(w) + eps_small)
        if mu <= 0:
            return 0.0
        return float(np.sum(w * np.log((mu + eps_small) / v)) / (np.sum(w) + eps_small))

    def _gini_weighted(values, weights):
        # Gini via Lorenz area (weighted)
        v = np.asarray(values, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0)
        v = v[mask]
        w = w[mask]
        if v.size == 0:
            return 0.0
        order = np.argsort(v)
        v = v[order]
        w = w[order]
        cw = np.cumsum(w)
        W = cw[-1]
        y = np.cumsum(v * w)
        Y = y[-1]
        if Y <= 0 or W <= 0:
            return 0.0
        x_lor = np.insert(cw / W, 0, 0.0)
        y_lor = np.insert(y / Y, 0, 0.0)
        B = np.trapezoid(y_lor, x_lor)
        return float(1.0 - 2.0 * B)

    def _concentration_index(values_pc, weights, rank_on):
        # Rank population by rank_on (ascending), compute concentration index of variable with weights
        v_pc = np.asarray(values_pc, dtype=float)
        w = np.asarray(weights, dtype=float)
        r = np.asarray(rank_on, dtype=float)
        mask = (w > 0)
        v_pc = v_pc[mask]
        w = w[mask]
        r = r[mask]
        if v_pc.size == 0:
            return 0.0
        order = np.argsort(r)
        v_pc = v_pc[order]
        w = w[order]
        cw = np.cumsum(w)
        W = cw[-1]
        y = np.cumsum(v_pc * w)
        Y = y[-1]
        if Y <= 0 or W <= 0:
            return 0.0
        x_lor = np.insert(cw / W, 0, 0.0)
        y_lor = np.insert(y / Y, 0, 0.0)
        B = np.trapezoid(y_lor, x_lor)
        return float(1.0 - 2.0 * B)

    def _hoover(values_pc, weights):
        v_pc = np.asarray(values_pc, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0)
        v_pc = v_pc[mask]
        w = w[mask]
        total_v = np.sum(w * v_pc)
        total_w = np.sum(w)
        if total_v <= 0 or total_w <= 0:
            return 0.0
        share_v = (w * v_pc) / total_v
        share_w = w / total_w
        return float(0.5 * np.sum(np.abs(share_v - share_w)))

    def _palma(values_pc, weights, rank_on):
        v_pc = np.asarray(values_pc, dtype=float)
        w = np.asarray(weights, dtype=float)
        r = np.asarray(rank_on, dtype=float)
        mask = (w > 0)
        v_pc = v_pc[mask]
        w = w[mask]
        r = r[mask]
        if v_pc.size == 0:
            return np.nan
        order = np.argsort(r)
        v_pc = v_pc[order]
        w = w[order]
        cw = np.cumsum(w)
        W = cw[-1]
        if W <= 0:
            return np.nan
        # shares of benefit across population when ranked by income
        ben = v_pc * w
        ben_cum = np.cumsum(ben)
        Y = ben_cum[-1]
        if Y <= 0:
            return np.nan
        # bottom 40% (poorest)
        bottom_mask = cw <= 0.4 * W
        bottom_share = ben[bottom_mask].sum() / Y if np.any(bottom_mask) else 0.0
        # top 10% (richest)
        top_mask = cw > 0.9 * W
        top_share = ben[top_mask].sum() / Y if np.any(top_mask) else 0.0
        if bottom_share <= 0:
            return np.inf
        return float(top_share / bottom_share)

    metrics_rows = []
    print("- Extended core metrics (Atkinson, GE(0), Kakwani, Hoover, Palma):")
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        w = tmp['num_points'].to_numpy()
        income_pc = tmp['avg_price'].to_numpy()  # income proxy per person
        benefit_pc = tmp['benefit_pc'].to_numpy()
        residual_pc = tmp['residual_pc'].to_numpy()

        # Atkinson for residual and benefit
        A_res_e05 = _atkinson(residual_pc, w, 0.5)
        A_res_e10 = _atkinson(residual_pc, w, 1.0)
        A_res_e20 = _atkinson(residual_pc, w, 2.0)
        A_ben_e05 = _atkinson(benefit_pc, w, 0.5)
        A_ben_e10 = _atkinson(benefit_pc, w, 1.0)
        A_ben_e20 = _atkinson(benefit_pc, w, 2.0)

        # GE(0) for residual and benefit
        GE0_res = _ge0(residual_pc, w)
        GE0_ben = _ge0(benefit_pc, w)

        # Kakwani for benefits (progressivity relative to income)
        G_income = _gini_weighted(income_pc, w)
        C_benefit = _concentration_index(benefit_pc, w, tmp['avg_price'].to_numpy())
        Kakwani = G_income - C_benefit  # positive => pro-poor benefits

        # Hoover (benefit distribution across population)
        Hoover = _hoover(benefit_pc, w)

        # Palma (benefit, top10/bottom40 by income)
        Palma = _palma(benefit_pc, w, tmp['avg_price'].to_numpy())

        metrics_rows.append({
            'tag': tag,
            'strategy': name,
            'Atkinson_res_eps0.5': A_res_e05,
            'Atkinson_res_eps1.0': A_res_e10,
            'Atkinson_res_eps2.0': A_res_e20,
            'Atkinson_ben_eps0.5': A_ben_e05,
            'Atkinson_ben_eps1.0': A_ben_e10,
            'Atkinson_ben_eps2.0': A_ben_e20,
            'GE0_residual_pc': GE0_res,
            'GE0_benefit_pc': GE0_ben,
            'Kakwani_benefit_vs_income': Kakwani,
            'Hoover_benefit': Hoover,
            'Palma_benefit_top10_bottom40': Palma
        })

        print(f"  {name}: A_res(0.5/1/2)=({A_res_e05:.4f}/{A_res_e10:.4f}/{A_res_e20:.4f}), "
              f"A_ben(0.5/1/2)=({A_ben_e05:.4f}/{A_ben_e10:.4f}/{A_ben_e20:.4f}), "
              f"GE0_res={GE0_res:.4f}, GE0_ben={GE0_ben:.4f}, "
              f"Kakwani={Kakwani:.4f}, Hoover={Hoover:.4f}, Palma={Palma:.3f}")

    # save metrics
    try:
        os.makedirs("opt_graph", exist_ok=True)
        import csv
        out_csv = os.path.join("opt_graph", f"fairness_metrics_{tag}.csv")
        fieldnames = list(metrics_rows[0].keys()) if metrics_rows else []
        with open(out_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in metrics_rows:
                writer.writerow(row)
        print(f"[Saved] {out_csv}")
    except Exception as e:
        print(f"[Warn] Failed to save metrics CSV: {e}")

    # --- Advanced Analysis: SII/RII, Spatial HHI/KL, GE(1) (Theil T) Decomposition ---
    print("- Advanced fairness analysis (SII/RII, HHI, KL, GE decomposition):")

    # 1) Slope Index of Inequality (SII) and Relative Index of Inequality (RII)
    def _sii_rii(benefit_pc, income, weights):
        """Calculate SII and RII using weighted regression on fractional income rank"""
        b = np.asarray(benefit_pc, dtype=float)
        y = np.asarray(income, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0) & np.isfinite(b) & np.isfinite(y)
        if not np.any(mask):
            return 0.0, 0.0
        b = b[mask]
        y = y[mask]
        w = w[mask]
        order = np.argsort(y)
        b = b[order]
        y = y[order]
        w = w[order]
        cum_w = np.cumsum(w)
        W = cum_w[-1]
        if W <= 0:
            return 0.0, 0.0
        rank_frac = (cum_w - 0.5 * w) / W
        w_sum = np.sum(w)
        mean_rank = np.sum(w * rank_frac) / w_sum
        mean_benefit = np.sum(w * b) / w_sum
        cov_rb = np.sum(w * (rank_frac - mean_rank) * (b - mean_benefit)) / w_sum
        var_r = np.sum(w * (rank_frac - mean_rank)**2) / w_sum
        if var_r <= 0:
            return 0.0, 0.0
        SII = cov_rb / var_r
        RII = SII / (mean_benefit + eps_small) if mean_benefit > 0 else 0.0
        return float(SII), float(RII)

    sii_rii_results = {}
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        SII, RII = _sii_rii(tmp['benefit_pc'].to_numpy(), tmp['avg_price'].to_numpy(), tmp['num_points'].to_numpy())
        sii_rii_results[name] = (SII, RII)
        print(f"  {name}: SII={SII:.4f}, RII={RII:.4f}")

    # 2) Spatial concentration: Herfindahl-Hirschman Index (HHI)
    def _hhi(allocation_pc, weights):
        a = np.asarray(allocation_pc, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0) & (a >= 0)
        if not np.any(mask):
            return 0.0
        a = a[mask]
        w = w[mask]
        total_alloc = np.sum(a * w)
        if total_alloc <= 0:
            return 0.0
        shares = (a * w) / total_alloc
        return float(np.sum(shares**2))

    hhi_results = {}
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        HHI = _hhi(tmp['benefit_pc'].to_numpy(), tmp['num_points'].to_numpy())
        hhi_results[name] = HHI
        print(f"  {name}: HHI={HHI:.4f}")

    # 3) KL Divergence against baselines (population and flood-risk)
    def _kl_divergence(observed, reference, weights):
        obs = np.asarray(observed, dtype=float)
        ref = np.asarray(reference, dtype=float)
        w = np.asarray(weights, dtype=float)
        mask = (w > 0) & (obs > eps_small) & (ref > eps_small)
        if not np.any(mask):
            return 0.0
        obs = obs[mask]
        ref = ref[mask]
        w = w[mask]
        obs_total = np.sum(w * obs)
        ref_total = np.sum(w * ref)
        if obs_total <= 0 or ref_total <= 0:
            return 0.0
        p_obs = (w * obs) / obs_total
        p_ref = (w * ref) / ref_total
        kl = np.sum(p_obs * np.log(p_obs / (p_ref + eps_small) + eps_small))
        return float(kl)

    kl_results = {}
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        benefit_pc = tmp['benefit_pc'].to_numpy()
        pop_density = tmp['num_points'].to_numpy()
        flood_risk = tmp['flood_volume'].to_numpy() / (tmp['num_points'].to_numpy() + eps_small)
        weights = tmp['num_points'].to_numpy()
        KL_pop = _kl_divergence(benefit_pc, pop_density, weights)
        KL_flood = _kl_divergence(benefit_pc, flood_risk, weights)
        kl_results[name] = (KL_pop, KL_flood)
        print(f"  {name}: KL_vs_pop={KL_pop:.4f}, KL_vs_flood={KL_flood:.4f}")

    # 4) Theil T (GE(1)) Between/Within decomposition by income quantiles
    def _theil_decomposition(values_pc, weights, groups):
        v = np.asarray(values_pc, dtype=float)
        w = np.asarray(weights, dtype=float)
        g = np.asarray(groups)
        mask = (w > 0) & (v > eps_small) & pd.notna(g)
        if not np.any(mask):
            return 0.0, 0.0, 0.0, {}
        v = v[mask]
        w = w[mask]
        g = g[mask]
        mu_total = np.sum(w * v) / np.sum(w)
        if mu_total <= 0:
            return 0.0, 0.0, 0.0, {}
        unique_groups = np.unique(g)
        group_stats = {}
        for group in unique_groups:
            gm = (g == group)
            if not np.any(gm):
                continue
            v_g = v[gm]
            w_g = w[gm]
            W_g = np.sum(w_g)
            mu_g = np.sum(w_g * v_g) / W_g if W_g > 0 else 0.0
            if mu_g > 0:
                z_g = v_g / mu_g
                T_within_g = np.sum(w_g * z_g * np.log(z_g + eps_small)) / W_g
            else:
                T_within_g = 0.0
            group_stats[group] = {
                'weight_share': W_g / np.sum(w),
                'mean_ratio': mu_g / mu_total,
                'within_theil': T_within_g
            }
        T_between = 0.0
        for stats in group_stats.values():
            s_g = stats['weight_share']
            ratio = stats['mean_ratio']
            if ratio > 0:
                T_between += s_g * ratio * np.log(ratio + eps_small)
        T_within = 0.0
        for stats in group_stats.values():
            s_g = stats['weight_share']
            ratio = stats['mean_ratio']
            T_within += s_g * ratio * stats['within_theil']
        T_total = T_between + T_within
        return float(T_total), float(T_between), float(T_within), group_stats

    theil_decomp_results = {}
    for name, sol in [("efficient", sol_eff), ("equity", sol_eq), ("proportional", sol_prop)]:
        tmp = _merge_with_effect(sol)
        if 'income_quantile' in merged_base.columns:
            quantiles = merged_base.set_index('hex_id')['income_quantile'].reindex(tmp['hex_id']).values
        else:
            rk = tmp['avg_price'].rank(method='first', ascending=True)
            try:
                quantiles = pd.qcut(rk, 4, labels=['Q1','Q2','Q3','Q4']).astype(str).values
            except Exception:
                quantiles = np.full(len(tmp), 'Q4')
        T_total, T_between, T_within, group_stats = _theil_decomposition(
            tmp['benefit_pc'].to_numpy(), tmp['num_points'].to_numpy(), quantiles
        )
        theil_decomp_results[name] = {
            'total': T_total,
            'between': T_between,
            'within': T_within,
            'group_stats': group_stats
        }
        between_pct = (T_between / T_total * 100) if T_total > 0 else 0.0
        within_pct = (T_within / T_total * 100) if T_total > 0 else 0.0
        print(f"  {name}: Theil_total={T_total:.4f}, Between={T_between:.4f} ({between_pct:.1f}%), Within={T_within:.4f} ({within_pct:.1f}%)")

    # 5) Visualization: Theil T Decomposition stacked bar
    try:
        strategies = list(theil_decomp_results.keys())
        between_vals = [theil_decomp_results[s]['between'] for s in strategies]
        within_vals = [theil_decomp_results[s]['within'] for s in strategies]
        fig, ax = plt.subplots(figsize=(8, 6))
        x_pos = np.arange(len(strategies))
        width = 0.6
        ax.bar(x_pos, between_vals, width, label='Between-group', color='steelblue', alpha=0.85)
        ax.bar(x_pos, within_vals, width, bottom=between_vals, label='Within-group', color='salmon', alpha=0.85)
        ax.set_xlabel('Allocation Strategy')
        ax.set_ylabel('Theil T Index')
        ax.set_title(f'Theil T Decomposition: Between vs Within (tag={tag})')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(strategies)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        os.makedirs("opt_graph", exist_ok=True)
        theil_decomp_path = os.path.join("opt_graph", f"theil_decomposition_{tag}.png")
        plt.savefig(theil_decomp_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"[Saved] {theil_decomp_path}")
    except Exception as e:
        print(f"[Warn] Failed to create Theil decomposition plot: {e}")

    # 6) Save Advanced Metrics CSV
    try:
        import csv
        advanced_metrics_rows = []
        for name in ["efficient","equity","proportional"]:
            SII, RII = sii_rii_results[name]
            HHI = hhi_results[name]
            KL_pop, KL_flood = kl_results[name]
            theil_data = theil_decomp_results[name]
            advanced_metrics_rows.append({
                'tag': tag,
                'strategy': name,
                'SII_slope_index': SII,
                'RII_relative_index': RII,
                'HHI_spatial_concentration': HHI,
                'KL_vs_population_baseline': KL_pop,
                'KL_vs_flood_baseline': KL_flood,
                'Theil_total': theil_data['total'],
                'Theil_between_groups': theil_data['between'],
                'Theil_within_groups': theil_data['within'],
                'Theil_between_pct': (theil_data['between'] / theil_data['total'] * 100) if theil_data['total'] > 0 else 0.0
            })
        advanced_csv = os.path.join("opt_graph", f"advanced_fairness_metrics_{tag}.csv")
        fieldnames = list(advanced_metrics_rows[0].keys()) if advanced_metrics_rows else []
        with open(advanced_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in advanced_metrics_rows:
                writer.writerow(row)
        print(f"[Saved] {advanced_csv}")
    except Exception as e:
        print(f"[Warn] Failed to save advanced metrics CSV: {e}")


# 额外诊断（B=3e5）
extra_diagnostics(sol_eff, sol_eq, sol_prop, merged, tag="B3e5", topN=100)

# 第二轮：B 调整为 1.0e5 并重复求解与诊断
B_backup = B
B = 1.0e5
sol_eff_b2   = solve_allocation(df, mode='efficient')
sol_eq_b2    = solve_allocation(df, mode='equity')
sol_prop_b2  = solve_allocation(df, mode='proportional')

extra_diagnostics(sol_eff_b2, sol_eq_b2, sol_prop_b2, merged, tag="B1e5", topN=100)

# 恢复 B
B = B_backup

