import pickle
import numpy as np
import pandas as pd
from openxai.dataloader import ReturnLoaders
import os

# 출력 폴더 생성
os.makedirs('output/fairness', exist_ok=True)

# 데이터 로드
print("데이터 로드 중...")
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_test = testloader.dataset.data
y_test = testloader.dataset.targets.values
feature_names = testloader.dataset.feature_names

# 민감 속성 정의
sensitive_attrs = {
    'sex':  {'col_idx': 6,  'group0': 'Female', 'group1': 'Male'},
    'race': {'col_idx': 11, 'group0': 'Non-White', 'group1': 'White'}
}

# 모델 및 XAI 방법 목록
model_names = ['lr', 'ann', 'svm', 'mlp_shallow', 'mlp_deep', 'dt', 'rf', 'xgb', 'lgbm']
xai_methods = ['shap', 'lime', 'random']

results = []

for model_name in model_names:
    print(f"\n========== {model_name} ==========")

    for xai_method in xai_methods:
        print(f"  {xai_method} Fairness 계산 중...")
        try:
            # XAI 결과 로드
            exp_df = pd.read_csv(f'output/xai/{model_name}_{xai_method}.csv')
            explanations = exp_df.values  # (9045, 13)

            for attr_name, attr_info in sensitive_attrs.items():
                col_idx = attr_info['col_idx']
                group0_name = attr_info['group0']
                group1_name = attr_info['group1']

                # 그룹 분리
                group0_mask = X_test[:, col_idx] == 0  # Female / Non-White
                group1_mask = X_test[:, col_idx] == 1  # Male / White

                exp_group0 = explanations[group0_mask]  # 그룹0 설명
                exp_group1 = explanations[group1_mask]  # 그룹1 설명

                # 1. 평균 중요도 차이 (Mean Absolute Difference)
                mean_imp_group0 = np.mean(np.abs(exp_group0), axis=0)
                mean_imp_group1 = np.mean(np.abs(exp_group1), axis=0)
                mad = np.mean(np.abs(mean_imp_group1 - mean_imp_group0))

                # 2. 순위 차이 (Rank Difference)
                rank_group0 = np.argsort(np.argsort(-mean_imp_group0))
                rank_group1 = np.argsort(np.argsort(-mean_imp_group1))
                rank_diff = np.mean(np.abs(rank_group1 - rank_group0))

                print(f"    [{attr_name}] MAD: {mad:.4f} / Rank Diff: {rank_diff:.4f} "
                      f"(그룹0: {len(exp_group0)}개, 그룹1: {len(exp_group1)}개)")

                results.append({
                    'model': model_name,
                    'xai_method': xai_method,
                    'sensitive_attr': attr_name,
                    'group0': group0_name,
                    'group1': group1_name,
                    'n_group0': len(exp_group0),
                    'n_group1': len(exp_group1),
                    'MAD': round(mad, 4),
                    'Rank_Diff': round(rank_diff, 4)
                })

        except Exception as e:
            print(f"  오류: {e}")

# 결과 저장
df_results = pd.DataFrame(results)
df_results.to_csv('output/fairness/fairness_results.csv', index=False)
print("\n========== 최종 결과 ==========")
print(df_results.to_string(index=False))
print("\nFairness 평가 완료!")