import pickle
import numpy as np
import pandas as pd
from openxai.dataloader import ReturnLoaders
from openxai import Explainer, LoadModel
from openxai.explainers import RandomBaseline
import os
import torch
import torch.nn as nn

# 출력 폴더 생성
os.makedirs('output/xai', exist_ok=True)

# 데이터 로드
print("데이터 로드 중...")
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_train = trainloader.dataset.data
y_train = trainloader.dataset.targets.values
X_test = testloader.dataset.data
y_test = testloader.dataset.targets.values
feature_names = trainloader.dataset.feature_names

X_train_tensor = torch.FloatTensor(X_train)
X_test_tensor = torch.FloatTensor(X_test)

# sklearn 모델을 PyTorch 호환 래퍼로 감싸기
class SklearnWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        proba = self.model.predict_proba(x)
        return torch.FloatTensor(proba)

    def predict(self, x):
        return self.forward(x)

    def predict_proba(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        return self.model.predict_proba(x)

# 모델 로드 함수
def load_model(name):
    if name == 'lr':
        return LoadModel(data_name='adult', ml_model='lr', pretrained=True)
    elif name == 'ann':
        return LoadModel(data_name='adult', ml_model='ann', pretrained=True)
    else:
        with open(f'output/models/{name}.pkl', 'rb') as f:
            sklearn_model = pickle.load(f)
        return SklearnWrapper(sklearn_model)

# 모델 목록
model_names = ['lr', 'ann', 'svm', 'mlp_shallow', 'mlp_deep', 'dt', 'rf', 'xgb', 'lgbm']

# 이미 완료된 모델/방법 스킵하는 함수
def is_done(model_name, method):
    return os.path.exists(f'output/xai/{model_name}_{method}.csv')

# XAI 분석 실행
for model_name in model_names:
    print(f"\n========== {model_name} ==========")
    
    # 이미 3개 다 완료된 모델은 스킵
    if all(is_done(model_name, m) for m in ['shap', 'lime', 'random']):
        print(f"  이미 완료된 모델, 스킵!")
        continue
    
    model = load_model(model_name)

    # SHAP
    if is_done(model_name, 'shap'):
        print(f"  shap 이미 완료, 스킵!")
    else:
        print(f"  shap 계산 중...")
        try:
            # RF, DT는 TreeExplainer로 빠르게 처리
            if model_name in ['rf', 'dt', 'xgb', 'lgbm']:
                import shap
                with open(f'output/models/{model_name}.pkl', 'rb') as f:
                    raw_model = pickle.load(f)
                explainer_shap = shap.TreeExplainer(raw_model)
                explanations = explainer_shap.shap_values(X_test)
                if isinstance(explanations, list):
                        explanations = explanations[1]  # 클래스 1 기준
                elif len(explanations.shape) == 3:
                        explanations = explanations[:, :, 1]  # 클래스 1 기준
                pd.DataFrame(explanations, columns=feature_names).to_csv(f'output/xai/{model_name}_shap.csv', index=False)
                print(f"  shap 저장 완료! shape: {explanations.shape}")
            else:
                explainer = Explainer(method='shap', model=model, param_dict={})
                explanations = []
                for i in range(len(X_test_tensor)):
                    exp = explainer.get_explanations(
                        x=X_test_tensor[i].unsqueeze(0),
                        label=torch.tensor([int(y_test[i])])
                    )
                    explanations.append(exp.detach().numpy().flatten())
                explanations = np.array(explanations)
                pd.DataFrame(explanations, columns=feature_names).to_csv(f'output/xai/{model_name}_shap.csv', index=False)
                print(f"  shap 저장 완료! shape: {explanations.shape}")
        except Exception as e:
            print(f"  shap 오류: {e}")

    # LIME
    if is_done(model_name, 'lime'):
        print(f"  lime 이미 완료, 스킵!")
    else:
        print(f"  lime 계산 중...")
        try:
            explainer = Explainer(method='lime', model=model, param_dict={'data': X_train_tensor})
            explanations = []
            for i in range(len(X_test_tensor)):
                exp = explainer.get_explanations(
                    x=X_test_tensor[i].unsqueeze(0),
                    label=torch.tensor([int(y_test[i])])
                )
                explanations.append(exp.detach().numpy().flatten())
            explanations = np.array(explanations)
            pd.DataFrame(explanations, columns=feature_names).to_csv(f'output/xai/{model_name}_lime.csv', index=False)
            print(f"  lime 저장 완료! shape: {explanations.shape}")
        except Exception as e:
            print(f"  lime 오류: {e}")

    # Random Baseline
    if is_done(model_name, 'random'):
        print(f"  random 이미 완료, 스킵!")
    else:
        print(f"  random 계산 중...")
        try:
            explainer = RandomBaseline(model=model, seed=42)
            explanations = []
            for i in range(len(X_test_tensor)):
                exp = explainer.get_explanations(
                    x=X_test_tensor[i].unsqueeze(0),
                    label=torch.tensor([int(y_test[i])])
                )
                explanations.append(exp.detach().numpy().flatten())
            explanations = np.array(explanations)
            pd.DataFrame(explanations, columns=feature_names).to_csv(f'output/xai/{model_name}_random.csv', index=False)
            print(f"  random 저장 완료! shape: {explanations.shape}")
        except Exception as e:
            print(f"  random 오류: {e}")

print("\n모든 XAI 분석 완료!")