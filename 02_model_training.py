import pickle
import numpy as np
from openxai.dataloader import ReturnLoaders
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import os

# 데이터 로드
print("데이터 로드 중...")
trainloader, testloader = ReturnLoaders(data_name='adult', download=False)
X_train = trainloader.dataset.data
y_train = trainloader.dataset.targets.values
X_test = testloader.dataset.data
y_test = testloader.dataset.targets.values

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# 출력 폴더 생성
os.makedirs('output/models', exist_ok=True)

# 모델 정의
models = {
    'svm':       SVC(kernel='linear', probability=True, random_state=42),
    'mlp_shallow': MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42),
    'mlp_deep':  MLPClassifier(hidden_layer_sizes=(128, 64, 32, 16), max_iter=1000, random_state=42),
    'dt':        DecisionTreeClassifier(random_state=42),
    'rf':        RandomForestClassifier(n_estimators=100, random_state=42),
    'xgb':       XGBClassifier(random_state=42, eval_metric='logloss'),
    'lgbm':      LGBMClassifier(random_state=42, verbose=-1),
}

# 모델 학습 및 저장
for name, model in models.items():
    print(f"\n{name} 학습 중...")
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"{name} 정확도: {acc:.4f}")
    with open(f'output/models/{name}.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"{name} 저장 완료!")

print("\n모든 모델 학습 완료!")