import os
from config import DATA_DIR
import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, LeaveOneOut
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.utils import resample

df = pd.read_csv(
    os.path.join(DATA_DIR, "data.csv"),
    encoding='cp949'
)

vectorizer = TfidfVectorizer(max_features=5000, analyzer='char_wb', ngram_range=(2, 4))
X = vectorizer.fit_transform(df['model_input']).toarray()
y = df['label'].values

np.random.seed(42)
shuffle_idx = np.random.permutation(len(y))
X = X[shuffle_idx]
y = y[shuffle_idx]

print(f"데이터 셋업 완료: 총 {len(y)}개 (Label 1: {sum(y==1)}개, Label 0: {sum(y==0)}개)")
print(f"TF-IDF 벡터 차원: {X.shape[1]}차원\n")

model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
results = []

start = time.time()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
score = accuracy_score(y_test, model.predict(X_test))
results.append({
    '검증 방법': '1. 홀드아웃 (8:2 분할)',
    '평균 정확도': score,
    '표준편차(안정성)': 0.0,
    '소요 시간(초)': time.time() - start
})
print(f"홀드아웃 완료: {score:.4f}")

start = time.time()
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for train_idx, test_idx in kfold.split(X):
    model.fit(X[train_idx], y[train_idx])
    scores.append(accuracy_score(y[test_idx], model.predict(X[test_idx])))
results.append({
    '검증 방법': '2. 일반 K-Fold CV (5-Fold)',
    '평균 정확도': np.mean(scores),
    '표준편차(안정성)': np.std(scores),
    '소요 시간(초)': time.time() - start
})
print(f"K-Fold 완료: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

start = time.time()
skfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for train_idx, test_idx in skfold.split(X, y):
    model.fit(X[train_idx], y[train_idx])
    scores.append(accuracy_score(y[test_idx], model.predict(X[test_idx])))
results.append({
    '검증 방법': '3. 층화 K-Fold CV (5-Fold)',
    '평균 정확도': np.mean(scores),
    '표준편차(안정성)': np.std(scores),
    '소요 시간(초)': time.time() - start
})
print(f"층화 K-Fold 완료: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

start = time.time()
boot_scores = []
for i in range(30):
    boot_idx = np.random.choice(len(y), size=len(y), replace=True)
    oob_idx  = list(set(range(len(y))) - set(boot_idx))  
    if len(oob_idx) > 0:
        model.fit(X[boot_idx], y[boot_idx])
        boot_scores.append(accuracy_score(y[oob_idx], model.predict(X[oob_idx])))
results.append({
    '검증 방법': '4. 부트스트랩 (30회 OOB)',
    '평균 정확도': np.mean(boot_scores),
    '표준편차(안정성)': np.std(boot_scores),
    '소요 시간(초)': time.time() - start
})
print(f"부트스트랩 완료: {np.mean(boot_scores):.4f} ± {np.std(boot_scores):.4f}")

print("LOOCV 실행 중... (2,512번 학습, 수 분 소요)")
start = time.time()
loo = LeaveOneOut()
loo_scores = []
for train_idx, test_idx in loo.split(X):
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    loo_scores.append(int(pred[0] == y[test_idx][0]))
results.append({
    '검증 방법': '5. LOOCV (2,512회)',
    '평균 정확도': np.mean(loo_scores),
    '표준편차(안정성)': np.std(loo_scores),
    '소요 시간(초)': time.time() - start
})
print(f"LOOCV 완료: {np.mean(loo_scores):.4f}")

df_results = pd.DataFrame(results)
df_results['평균 정확도']     = df_results['평균 정확도'].map('{:.4f}'.format)
df_results['표준편차(안정성)'] = df_results['표준편차(안정성)'].map('{:.4f}'.format)
df_results['소요 시간(초)']   = df_results['소요 시간(초)'].map('{:.2f}'.format)

print("\n[검증 방법별 최종 결과]")
print("※ TF-IDF(char 2-4gram) + Logistic Regression으로 실제 댓글 데이터 기반 비교")
print("※ KoELECTRA 직접 비교는 LOOCV 2512번 학습이 불가하여 경량 모델로 대체")
print()
print(df_results.to_string(index=False))

# TF-IDF 벡터화
vectorizer = TfidfVectorizer(
    max_features=5000,
    analyzer='char_wb',    # 문자 단위 분석 (어절 경계 포함)
    ngram_range=(2, 4)     # 2~4글자 단위 조합 추출
)
