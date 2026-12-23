import os
from config import DATA_DIR
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)

df = pd.read_excel(os.path.join(DATA_DIR, "test2.xlsx"))

y_true = df['labels'].tolist()
y_pred = df['prods'].tolist()

acc  = accuracy_score(y_true, y_pred)
f1   = f1_score(y_true, y_pred, average='weighted')
prec = precision_score(y_true, y_pred, average='weighted')
rec  = recall_score(y_true, y_pred, average='weighted')
cm   = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("=" * 55)
print("  최종 성능 평가 결과")
print("=" * 55)
print(f"  Accuracy  : {acc:.4f} ({int(acc*len(df))}/{len(df)})")
print(f"  F1-Score  : {f1:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")

pr_h = precision_score(y_true, y_pred, pos_label=1, average='binary')
re_h = recall_score(y_true, y_pred, pos_label=1, average='binary')
f1_h = f1_score(y_true, y_pred, pos_label=1, average='binary')
pr_n = precision_score(y_true, y_pred, pos_label=0, average='binary')
re_n = recall_score(y_true, y_pred, pos_label=0, average='binary')
f1_n = f1_score(y_true, y_pred, pos_label=0, average='binary')

print(f"\n  클래스별 지표")
print(f"  혐오(1) - Precision: {pr_h:.4f} | Recall: {re_h:.4f} | F1: {f1_h:.4f}")
print(f"  정상(0) - Precision: {pr_n:.4f} | Recall: {re_n:.4f} | F1: {f1_n:.4f}")

# ── 혼동 행렬 ──────────────────────────────────────────
print(f"\n  혼동 행렬")
print(f"               예측 정상  예측 혐오")
print(f"  실제 정상(0):   {tn:3d}       {fp:3d}    (총 {tn+fp}개)")
print(f"  실제 혐오(1):   {fn:3d}       {tp:3d}    (총 {fn+tp}개)")
print(f"  오분류: {fp+fn}개 (FN:{fn}개, FP:{fp}개)")
print("=" * 55)

# ── 오탐/미탐 케이스 추출 ──────────────────────────────
df['final_pred'] = y_pred

# FN, FP
fn_cases = df[(df['labels'] == 1) & (df['final_pred'] == 0)]
fp_cases = df[(df['labels'] == 0) & (df['final_pred'] == 1)]

print(f"\n혐오 미탐지 FN ({len(fn_cases)}개) — 혐오인데 정상으로 분류")
print("-" * 55)
for _, row in fn_cases.iterrows():
    ctx = row['contexts'] if pd.notna(row['contexts']) else "(이전 맥락 유지)"
    print(f"  [맥락] {ctx}")
    print(f"  [댓글] {row['comments']}")
    print()

print(f"\n정상 오탐 FP ({len(fp_cases)}개) — 정상인데 혐오로 분류")
print("-" * 55)
for _, row in fp_cases.iterrows():
    ctx = row['contexts'] if pd.notna(row['contexts']) else "(이전 맥락 유지)"
    print(f"  [맥락] {ctx}")
    print(f"  [댓글] {row['comments']}")
    print()
