import pickle
import numpy as np
import pandas as pd
from openxai.dataloader import ReturnLoaders
from openxai import LoadModel
import torch
import torch.nn as nn
import os

os.makedirs('output/causality', exist_ok=True)

# 데이터 로드
print("데이터 로드 중...")
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_train = trainloader.dataset.data
y_train = trainloader.dataset.targets.values
X_test = testloader.dataset.data
y_test = testloader.dataset.targets.values
feature_names = testloader.dataset.feature_names
n_features = len(feature_names)

# 반대 클래스 평균값 계산 (개입에 사용)
X_train_class0 = X_train[y_train == 0]
X_train_class1 = X_train[y_train == 1]
mean_class0 = X_train_class0.mean(axis=0)
mean_class1 = X_train_class1.mean(axis=0)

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

    def predict(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return self.model.predict(x)

# 모델 로드
def load_model(name):
    if name == 'lr':
        return LoadModel(data_name='adult', ml_model='lr', pretrained=True)
    elif name == 'ann':
        return LoadModel(data_name='adult', ml_model='ann', pretrained=True)
    else:
        with open(f'output/models/{name}.pkl', 'rb') as f:
            return SklearnWrapper(pickle.load(f))

# 예측 함수
def predict(model, x, model_name):
    if model_name in ['lr', 'ann']:
        x_tensor = torch.FloatTensor(x.reshape(1, -1))
        with torch.no_grad():
            out = model(x_tensor)
        return int(torch.argmax(out).item())
    else:
        return int(model.predict(x.reshape(1, -1))[0])

# Causal Effect Score 계산 (단일 k)
def causal_effect_at_k(model, model_name, X_test, y_test, explanations, k):
    changed = 0
    total = len(X_test)

    for i in range(total):
        x = X_test[i].copy()
        exp = explanations[i]
        original_pred = predict(model, x, model_name)

        # 상위 k개 feature 선택
        top_k_idx = np.argsort(np.abs(exp))[-k:]

        # 반대 클래스 평균값으로 개입
        x_intervened = x.copy()
        if original_pred == 1:
            x_intervened[top_k_idx] = mean_class0[top_k_idx]
        else:
            x_intervened[top_k_idx] = mean_class1[top_k_idx]

        new_pred = predict(model, x_intervened, model_name)
        if new_pred != original_pred:
            changed += 1

    return changed / total

# 모델 및 XAI 방법
model_names = ['lr', 'ann', 'svm', 'mlp_shallow', 'mlp_deep', 'dt', 'rf', 'xgb', 'lgbm']
xai_methods = ['shap', 'lime']

# k값 범위 (1~12, 13/13=1.0 오류 방지)
k_values = list(range(1, n_features))  # 1~12

results = []

for model_name in model_names:
    print(f"\n========== {model_name} ==========")
    model = load_model(model_name)

    for xai_method in xai_methods:
        print(f"  {xai_method} CES AUC 계산 중 (k=1~{n_features-1})...")
        try:
            exp_df = pd.read_csv(f'output/xai/{model_name}_{xai_method}.csv')
            explanations = exp_df.values

            scores_per_k = []
            for k in k_values:
                score_k = causal_effect_at_k(
                    model, model_name, X_test, y_test, explanations, k
                )
                scores_per_k.append(score_k)
                print(f"    k={k}: CES={score_k:.4f}")

            # AUC 계산
            k_normalized = [k / n_features for k in k_values]
            ces_auc = np.trapezoid(scores_per_k, k_normalized)
            print(f"  → CES_AUC: {ces_auc:.4f}")

            results.append({
                'model': model_name,
                'xai_method': xai_method,
                'CES_AUC': round(ces_auc, 4)
            })

        except Exception as e:
            print(f"  오류: {e}")

# 저장
df_results = pd.DataFrame(results)
df_results.to_csv('output/causality/causality_results.csv', index=False)
print("\n========== 최종 결과 ==========")
print(df_results.to_string(index=False))
print("\nCausality AUC 평가 완료!")