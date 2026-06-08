import numpy as np
import pandas as pd
from itertools import product
from scipy.stats import pearsonr
import os

os.makedirs('output/crs', exist_ok=True)

# =====================
# 1. 데이터 로드
# =====================
print("데이터 로드 중...")

faith_df = pd.read_csv('output/faithfulness/faithfulness_results.csv')
stab_df = pd.read_csv('output/stability/stability_results.csv')
fair_df = pd.read_csv('output/fairness/fairness_results.csv')
fair_df = fair_df[fair_df['sensitive_attr'] == 'sex']
caus_df = pd.read_csv('output/causality/causality_results.csv')

accuracy = {
    'lr':          0.8325,
    'ann':         0.8462,
    'svm':         0.8383,
    'mlp_shallow': 0.8434,
    'mlp_deep':    0.8272,
    'dt':          0.7856,
    'rf':          0.8217,
    'xgb':         0.8409,
    'lgbm':        0.8402,
}

model_names = list(accuracy.keys())
xai_methods = ['shap', 'lime']

# =====================
# 2. 원본 점수 수집
# =====================
def get_faith_score(model, xai):
    row = faith_df[(faith_df['model'] == model) & (faith_df['xai_method'] == xai)]
    if len(row) == 0:
        return np.nan, np.nan
    return row['PGI_AUC'].values[0], row['PGU_AUC'].values[0]

def get_stab_score(model, xai):
    row = stab_df[(stab_df['model'] == model) & (stab_df['xai_method'] == xai)]
    if len(row) == 0:
        return np.nan
    return row['RIS'].values[0]

def get_fair_score(model, xai):
    row = fair_df[(fair_df['model'] == model) & (fair_df['xai_method'] == xai)]
    if len(row) == 0:
        return np.nan
    return row['MAD'].values[0]

def get_caus_score(model, xai):
    row = caus_df[(caus_df['model'] == model) & (caus_df['xai_method'] == xai)]
    if len(row) == 0:
        return np.nan
    return row['CES_AUC'].values[0]

raw_scores = []
for model in model_names:
    for xai in xai_methods:
        pgi, pgu = get_faith_score(model, xai)
        ris = get_stab_score(model, xai)
        mad = get_fair_score(model, xai)
        ces = get_caus_score(model, xai)
        raw_scores.append({
            'model': model,
            'xai_method': xai,
            'PGI': pgi,
            'PGU': pgu,
            'RIS': ris,
            'MAD': mad,
            'CES': ces,
            'Accuracy': accuracy[model]
        })

raw_df = pd.DataFrame(raw_scores)

# =====================
# 3. IQR 클리핑 + Min-Max 정규화
# =====================
def clip_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    clipped = series.clip(lower, upper)
    print(f"  클리핑: [{lower:.4f}, {upper:.4f}] → 변경된 값 {(series != clipped).sum()}개")
    return clipped

def minmax_norm(series):
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - mn) / (mx - mn)

print("\n[IQR 클리핑 적용]")
print("PGI:"); raw_df['PGI_c'] = clip_iqr(raw_df['PGI'])
print("PGU:"); raw_df['PGU_c'] = clip_iqr(raw_df['PGU'])
print("RIS:"); raw_df['RIS_c'] = clip_iqr(raw_df['RIS'])
print("MAD:"); raw_df['MAD_c'] = clip_iqr(raw_df['MAD'])
print("CES:"); raw_df['CES_c'] = clip_iqr(raw_df['CES'])

raw_df['PGI_norm'] = minmax_norm(raw_df['PGI_c'])
raw_df['PGU_norm'] = minmax_norm(raw_df['PGU_c'])
raw_df['RIS_norm'] = minmax_norm(raw_df['RIS_c'])
raw_df['MAD_norm'] = minmax_norm(raw_df['MAD_c'])
raw_df['CES_norm'] = minmax_norm(raw_df['CES_c'])

raw_df['F_norm']  = (raw_df['PGI_norm'] + (1 - raw_df['PGU_norm'])) / 2
raw_df['St_norm'] = 1 - raw_df['RIS_norm']
raw_df['Fa_norm'] = 1 - raw_df['MAD_norm']
raw_df['Ca_norm'] = raw_df['CES_norm']

print("\n[정규화 결과]")
print(raw_df[['model', 'xai_method', 'F_norm', 'St_norm', 'Fa_norm', 'Ca_norm']].to_string(index=False))

# =====================
# 4. Grid Search (참고용)
# =====================
print("\nGrid Search 시작 (참고용)...")

best_corr = -999
best_weights = None
weight_range = [round(i * 0.1, 1) for i in range(1, 8)]
results_gs = []

for a, b, g in product(weight_range, weight_range, weight_range):
    d = round(1.0 - a - b - g, 1)
    if d < 0.1 or d > 0.7:
        continue
    if abs(a + b + g + d - 1.0) > 0.001:
        continue

    crs = a * raw_df['F_norm'] + b * raw_df['St_norm'] + \
          g * raw_df['Fa_norm'] + d * raw_df['Ca_norm']

    temp_df = raw_df.copy()
    temp_df['CRS'] = crs
    model_crs = temp_df.groupby('model')['CRS'].mean()
    model_acc = pd.Series(accuracy)[model_crs.index]

    corr, _ = pearsonr(model_crs.values, model_acc.values)
    results_gs.append({'alpha': a, 'beta': b, 'gamma': g, 'delta': d, 'corr': corr})

    if corr > best_corr:
        best_corr = corr
        best_weights = (a, b, g, d)

print(f"Grid Search 최적 가중치: α={best_weights[0]}, β={best_weights[1]}, γ={best_weights[2]}, δ={best_weights[3]}")
print(f"Pearson 상관계수: {best_corr:.4f} → 낮아 균등 가중치 채택")

# =====================
# 5. 균등 가중치로 최종 CRS
# =====================
print(f"\n균등 가중치 적용: α=β=γ=δ=0.25")

raw_df['CRS'] = 0.25 * raw_df['F_norm'] + \
                0.25 * raw_df['St_norm'] + \
                0.25 * raw_df['Fa_norm'] + \
                0.25 * raw_df['Ca_norm']

final_crs = raw_df.groupby('model')['CRS'].mean().reset_index()
final_crs.columns = ['model', 'CRS_mean']
final_crs['Accuracy'] = final_crs['model'].map(accuracy)
final_crs = final_crs.sort_values('CRS_mean', ascending=False).reset_index(drop=True)
final_crs['Rank'] = range(1, len(final_crs) + 1)

print("\n========== 최종 CRS 결과 (균등 가중치) ==========")
print(final_crs.to_string(index=False))

# XAI 방법별 CRS
xai_crs = raw_df[['model', 'xai_method', 'CRS', 'F_norm', 'St_norm', 'Fa_norm', 'Ca_norm']].copy()
xai_crs = xai_crs.sort_values(['model', 'xai_method'])

print("\n[XAI 방법별 CRS]")
print(xai_crs[['model', 'xai_method', 'CRS']].to_string(index=False))

# 저장
final_crs.to_csv('output/crs/crs_final.csv', index=False)
xai_crs.to_csv('output/crs/crs_by_xai.csv', index=False)
pd.DataFrame(results_gs).to_csv('output/crs/grid_search_results.csv', index=False)

print(f"\nGrid Search 상관계수({best_corr:.4f}) 낮아 균등 가중치(0.25) 채택")
print("CRS 평가 완료!")