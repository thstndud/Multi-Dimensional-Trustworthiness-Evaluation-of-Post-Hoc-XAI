import pickle
import numpy as np
import pandas as pd
from openxai.dataloader import ReturnLoaders
from openxai import LoadModel
from openxai.evaluator import Evaluator
from openxai.explainers.perturbation_methods import NormalPerturbation
import torch
import torch.nn as nn
import os

os.makedirs('output/faithfulness', exist_ok=True)

# 데이터 로드
print("데이터 로드 중...")
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_test = testloader.dataset.data
y_test = testloader.dataset.targets.values
feature_metadata = testloader.dataset.feature_metadata
feature_names = testloader.dataset.feature_names
n_features = len(feature_names)

X_test_tensor = torch.FloatTensor(X_test)

# sklearn 래퍼
class SklearnWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return torch.FloatTensor(self.model.predict_proba(x))

    def predict_proba(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return self.model.predict_proba(x)

# 모델 로드
def load_model(name):
    if name == 'lr':
        return LoadModel(data_name='adult', ml_model='lr', pretrained=True)
    elif name == 'ann':
        return LoadModel(data_name='adult', ml_model='ann', pretrained=True)
    else:
        with open(f'output/models/{name}.pkl', 'rb') as f:
            return SklearnWrapper(pickle.load(f))

# Perturbation 설정
std = 0.1
perturb_method = NormalPerturbation(
    data_format='tabular',
    mean=0.0,
    std_dev=std,
    flip_percentage=np.sqrt(2 / np.pi) * std
)

# 모델 및 XAI 방법
model_names = ['lr', 'ann', 'svm', 'mlp_shallow', 'mlp_deep', 'dt', 'rf', 'xgb', 'lgbm']
xai_methods = ['shap', 'lime']

# k값 범위 (1~12, 13/13=1.0 오류 방지)
k_values = list(range(1, n_features))

results = []

for model_name in model_names:
    print(f"\n========== {model_name} ==========")
    model = load_model(model_name)

    for xai_method in xai_methods:
        print(f"  {xai_method} PGI/PGU 계산 중 (AUC over k=1~{n_features-1})...")
        try:
            exp_df = pd.read_csv(f'output/xai/{model_name}_{xai_method}.csv')
            explanations = torch.FloatTensor(exp_df.values)

            pgi_per_k = []
            pgu_per_k = []

            for k in k_values:
                k_float = round(k / n_features, 4)

                evaluator_pgi = Evaluator(model=model, metric='PGI')
                _, pgi_k = evaluator_pgi.evaluate(
                    explanations=explanations,
                    inputs=X_test_tensor,
                    k=k_float,
                    perturb_method=perturb_method,
                    feature_metadata=feature_metadata,
                    n_samples=100
                )
                pgi_per_k.append(pgi_k)

                evaluator_pgu = Evaluator(model=model, metric='PGU')
                _, pgu_k = evaluator_pgu.evaluate(
                    explanations=explanations,
                    inputs=X_test_tensor,
                    k=k_float,
                    perturb_method=perturb_method,
                    feature_metadata=feature_metadata,
                    n_samples=100
                )
                pgu_per_k.append(pgu_k)

                print(f"    k={k}: PGI={pgi_k:.4f}, PGU={pgu_k:.4f}")

            # AUC 계산
            k_normalized = [k / n_features for k in k_values]
            pgi_auc = np.trapezoid(pgi_per_k, k_normalized)
            pgu_auc = np.trapezoid(pgu_per_k, k_normalized)

            print(f"  → PGI_AUC: {pgi_auc:.4f} / PGU_AUC: {pgu_auc:.4f}")

            results.append({
                'model': model_name,
                'xai_method': xai_method,
                'PGI_AUC': round(pgi_auc, 4),
                'PGU_AUC': round(pgu_auc, 4)
            })

        except Exception as e:
            print(f"  오류: {e}")

# 저장
df_results = pd.DataFrame(results)
df_results.to_csv('output/faithfulness/faithfulness_results.csv', index=False)
print("\n========== 최종 결과 ==========")
print(df_results.to_string(index=False))
print("\nFaithfulness AUC 평가 완료!")