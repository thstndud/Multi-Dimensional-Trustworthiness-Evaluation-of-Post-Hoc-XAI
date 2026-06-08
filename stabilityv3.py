import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
from openxai.dataloader import ReturnLoaders
from openxai import Explainer, LoadModel
from openxai.explainers.perturbation_methods import NormalPerturbation
from openxai.metrics import eval_relative_stability
 
os.makedirs('output/stability', exist_ok=True)
 
CHECKPOINT_PATH = 'output/stability/stability_results_v3.csv'
 
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_train = trainloader.dataset.data
X_test  = testloader.dataset.data
feature_metadata = testloader.dataset.feature_metadata
 
X_train_tensor = torch.FloatTensor(X_train)
X_test_tensor  = torch.FloatTensor(X_test)
 
class SklearnWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.abbrv = model.__class__.__name__.lower()
        self.name  = model.__class__.__name__
 
    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return torch.FloatTensor(self.model.predict_proba(x))
 
    def predict(self, x):
        return self.forward(x)
 
    def predict_proba(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return self.model.predict_proba(x)
 
def load_model(name):
    if name == 'lr':
        return LoadModel(data_name='adult', ml_model='lr', pretrained=True)
    elif name == 'ann':
        return LoadModel(data_name='adult', ml_model='ann', pretrained=True)
    else:
        with open(f'output/models/{name}.pkl', 'rb') as f:
            return SklearnWrapper(pickle.load(f))
 
def remove_outliers_iqr(values):
    values = np.array(values)
    Q1 = np.percentile(values, 25)
    Q3 = np.percentile(values, 75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    filtered = values[(values >= lower) & (values <= upper)]
    return filtered
 
# ── 이미 완료된 결과 로드 ──────────────────────────────────────
if os.path.exists(CHECKPOINT_PATH):
    df_existing = pd.read_csv(CHECKPOINT_PATH)
    results = df_existing.to_dict('records')
    done_keys = set(zip(df_existing['model'], df_existing['xai_method']))
    print(f"✅ 체크포인트 로드: {len(results)}개 결과 복원")
    print(f"   완료된 항목: {done_keys}\n")
else:
    results = []
    done_keys = set()
    print("새로 시작합니다.\n")
 
# ── 설정 ──────────────────────────────────────────────────────
std = 0.1
perturb_method = NormalPerturbation(
    data_format='tabular', mean=0.0, std_dev=std,
    flip_percentage=np.sqrt(2 / np.pi) * std
)
 
model_names = ['lr', 'ann', 'svm', 'mlp_shallow', 'mlp_deep',
               'dt', 'rf', 'xgb', 'lgbm']
xai_methods = ['shap', 'lime']
N_SAMPLES   = 1000
 
# ── 메인 루프 ─────────────────────────────────────────────────
for model_name in model_names:
    # 해당 모델의 모든 xai_method가 완료됐으면 스킵
    all_done = all((model_name, xai) in done_keys for xai in xai_methods)
    if all_done:
        print(f"========== {model_name} : 이미 완료 → 스킵 ==========")
        continue
 
    print(f"\n========== {model_name} ==========")
    model = load_model(model_name)
 
    for xai_method in xai_methods:
        if (model_name, xai_method) in done_keys:
            print(f"  [{xai_method}] 이미 완료 → 스킵")
            continue
 
        print(f"  [{xai_method}] 계산 중...")
        try:
            param_dict = {'data': X_train_tensor} if xai_method == 'lime' else {}
            explainer  = Explainer(method=xai_method, model=model,
                                   param_dict=param_dict)
            inputs_sample = X_test_tensor[:N_SAMPLES]
 
            stability_ratios, _ = eval_relative_stability(
                explainer=explainer,
                inputs=inputs_sample,
                model=model,
                perturb_method=perturb_method,
                feature_metadata=feature_metadata,
                metric='RIS',
                n_samples=10,        # 50 → 10 (속도 개선)
                n_perturbations=5,   # 10 → 5  (속도 개선)
                seed=42
            )
 
            values   = np.array(stability_ratios)
            filtered = remove_outliers_iqr(values)
            n_removed = len(values) - len(filtered)
            ris = float(np.mean(filtered))
 
            print(f"  원본 평균: {np.mean(values):.4f}")
            print(f"  IQR 후 평균: {ris:.4f}  (제거 {n_removed}개/{len(values)}개)")
 
            row = {
                'model':              model_name,
                'xai_method':         xai_method,
                'RIS_raw_mean':       round(float(np.mean(values)), 4),
                'RIS_filtered':       round(ris, 4),
                'n_outliers_removed': n_removed,
                'n_valid':            len(filtered)
            }
 
        except Exception as e:
            print(f"  오류: {e}")
            row = {
                'model':              model_name,
                'xai_method':         xai_method,
                'RIS_raw_mean':       None,
                'RIS_filtered':       None,
                'n_outliers_removed': None,
                'n_valid':            None
            }
 
        results.append(row)
        done_keys.add((model_name, xai_method))
 
        # ✅ 매 항목 완료마다 즉시 저장
        pd.DataFrame(results).to_csv(CHECKPOINT_PATH, index=False)
        print(f"  💾 중간 저장 완료 → {CHECKPOINT_PATH}")
 
# ── 최종 출력 ─────────────────────────────────────────────────
df = pd.DataFrame(results)
df.to_csv(CHECKPOINT_PATH, index=False)
print("\n========== 최종 결과 ==========")
print(df.to_string(index=False))
print(f"\n완료! {CHECKPOINT_PATH} 저장됨")
 