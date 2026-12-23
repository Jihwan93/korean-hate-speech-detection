from config import DATA_DIR, MODEL_DIR
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix)
import pandas as pd
import numpy as np
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

DATA_PATH      = os.path.join(DATA_DIR, "final_data_v2.csv")
TEST_FILE_PATH = os.path.join(DATA_DIR, "test.xlsx")
META_SAVE_PATH = os.path.join(MODEL_DIR, "stacking_rf_meta.pkl")
LOG_PATH       = os.path.join(MODEL_DIR, "stacking_rf_log.txt")

TEMPERATURE      = 1.4
PERSON_THRESHOLD = 0.60
OBJECT_THRESHOLD = 0.65
BATCH_SIZE       = 32   

TOP6_MODELS = [
    {
        "name":     "kr-electra",
        "model_id": "snunlp/KR-ELECTRA-discriminator",
        "path":     os.path.join(MODEL_DIR, "kr-electra_final.pt")
    },
    {
        "name":     "klue-bert",
        "model_id": "klue/bert-base",
        "path":     os.path.join(MODEL_DIR, "klue-bert_final.pt")
    },
    {
        "name":     "klue-roberta",
        "model_id": "klue/roberta-base",
        "path":     os.path.join(MODEL_DIR, "klue-roberta_final.pt")
    },
    {
        "name":     "multilingual-e5",
        "model_id": "intfloat/multilingual-e5-small",
        "path":     os.path.join(MODEL_DIR, "multilingual-e5_final.pt")
    },
    {
        "name":     "distilkobert",
        "model_id": "monologg/distilkobert",
        "path":     os.path.join(MODEL_DIR, "distilkobert_final.pt")
    },
    {
        "name":     "roberta-ko",
        "model_id": "lassl/roberta-ko-small",
        "path":     os.path.join(MODEL_DIR, "roberta-ko_final.pt")
    },
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line      = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")

with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("=== Stacking RF 학습 시작 ===\n")

log(f"device: {device}")
log(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
log(f"DATA_PATH: {DATA_PATH}")
log(f"TEST_PATH: {TEST_FILE_PATH}")
log(f"META_SAVE: {META_SAVE_PATH}")


log("\n📦 데이터 로드 중...")
train_df = pd.read_csv(DATA_PATH, encoding='cp949')
log(f"학습 데이터: {len(train_df)}개 (혐오:{sum(train_df['label']==1)}, 정상:{sum(train_df['label']==0)})")

PERSON_KEYWORDS = ['여자','여성','남자','남성','사람','아이돌','치어리더','소녀','소년']

def get_prefix(context):
    if pd.isna(context) or str(context).strip() == '':
        return '[사람사진]'
    return '[사람사진]' if any(kw in str(context) for kw in PERSON_KEYWORDS) else '[사물사진]'

# 학습 데이터 prefix/comment 추출
train_df['prefix']       = train_df['model_input'].str.extract(r'(\[.+?\])')
train_df['prefix']       = train_df['prefix'].fillna('[사람사진]')
train_df['comment_only'] = train_df['model_input'].str.replace(r'\[.+?\]\s*', '', regex=True)

test_df = pd.read_excel(TEST_FILE_PATH)
log(f"테스트 데이터: {len(test_df)}개 (혐오:{sum(test_df['labels']==1)}, 정상:{sum(test_df['labels']==0)})")

prefixes, current_prefix = [], '[사람사진]'
for _, row in test_df.iterrows():
    if not pd.isna(row['contexts']) and str(row['contexts']).strip() != '':
        current_prefix = get_prefix(row['contexts'])
    prefixes.append(current_prefix)
test_df['prefix'] = prefixes

class SimpleDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding='max_length',
            return_tensors='pt'
        )

    def __len__(self):
        return len(self.encodings['input_ids'])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()
                if k != 'token_type_ids'}
def get_probs(model_info, texts):
    idx = TOP6_MODELS.index(model_info) + 1
    log(f"  [{idx}/6] {model_info['name']} 시작...")
    t0 = time.time()

    if not os.path.exists(model_info['path']):
        log(f"  ❌ 파일 없음: {model_info['path']}")
        return None

    tokenizer = AutoTokenizer.from_pretrained(
        model_info['model_id'], trust_remote_code=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_info['model_id'], num_labels=2, trust_remote_code=True
    )
    model.load_state_dict(torch.load(model_info['path'], map_location=device))
    model.to(device)
    model.eval()

    dataset    = SimpleDataset(texts, tokenizer)
    loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    probs_list = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch  = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            scaled = logits / TEMPERATURE
            probs  = F.softmax(scaled, dim=1)
            probs_list.extend(probs[:, 1].cpu().numpy())

            # 진행상황 10배치마다 출력
            if (i + 1) % 10 == 0:
                log(f"    배치 {i+1}/{len(loader)} 처리 중...")

    elapsed = time.time() - t0
    log(f"  ✅ {model_info['name']} 완료 ({len(probs_list)}개, {elapsed/60:.1f}분)")

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.array(probs_list)

# ──────────────────────────────────────────
# 1단계: 학습 데이터 확률 수집
# ──────────────────────────────────────────
log("\n" + "="*55)
log("⚖️  [1단계] 학습 데이터 확률 수집")
log("="*55)

train_texts = [
    f"{row['prefix']} {str(row['comment_only'])}"
    for _, row in train_df.iterrows()
]

train_probs = []
for m in TOP6_MODELS:
    probs = get_probs(m, train_texts)
    if probs is not None:
        train_probs.append(probs)

if len(train_probs) == 0:
    log("❌ 수집된 확률 없음. 모델 파일 경로 확인 필요.")
    exit()

X_train = np.stack(train_probs, axis=1)
y_train = train_df['label'].values
log(f"\n학습 메타 특징: {X_train.shape}")

# ──────────────────────────────────────────
# 2단계: Random Forest 메타 모델 학습
# ──────────────────────────────────────────
log("\n" + "="*55)
log("🌲 [2단계] Random Forest 메타 모델 학습")
log("="*55)

meta_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
meta_model.fit(X_train, y_train)

train_pred = meta_model.predict(X_train)
train_acc  = accuracy_score(y_train, train_pred)
train_f1   = f1_score(y_train, train_pred, average='weighted')
log(f"✅ 메타 모델 학습 완료")
log(f"   Train Accuracy: {train_acc:.4f}")
log(f"   Train F1:       {train_f1:.4f}")

log(f"\n📊 모델별 중요도 (Feature Importance):")
available = [m for m in TOP6_MODELS if os.path.exists(m['path'])]
for m, imp in zip(available, meta_model.feature_importances_):
    log(f"  {m['name']:22s}: {imp:.4f}")

# 저장
with open(META_SAVE_PATH, 'wb') as f:
    pickle.dump(meta_model, f)
log(f"\n✅ 메타 모델 저장 완료: {META_SAVE_PATH}")

# ──────────────────────────────────────────
# 3단계: 테스트 데이터 평가
# ──────────────────────────────────────────
log("\n" + "="*55)
log("📊 [3단계] test.xlsx 최종 평가")
log("="*55)

test_texts = [
    f"{row['prefix']} {str(row['comments'])}"
    for _, row in test_df.iterrows()
]

test_probs = []
for m in TOP6_MODELS:
    probs = get_probs(m, test_texts)
    if probs is not None:
        test_probs.append(probs)

X_test     = np.stack(test_probs, axis=1)
meta_probs = meta_model.predict_proba(X_test)[:, 1]

# prefix별 차등 임계값
final_preds = []
for i, prob in enumerate(meta_probs):
    thr = PERSON_THRESHOLD if test_df['prefix'].iloc[i] == '[사람사진]' else OBJECT_THRESHOLD
    final_preds.append(1 if prob >= thr else 0)

test_df['pred']      = final_preds
test_df['prob_hate'] = [round(p*100, 2) for p in meta_probs]

y_true = test_df['labels'].tolist()
y_pred = final_preds

acc   = accuracy_score(y_true, y_pred)
f1_w  = f1_score(y_true, y_pred, average='weighted')
pr_w  = precision_score(y_true, y_pred, average='weighted')
re_w  = recall_score(y_true, y_pred, average='weighted')
f1_h  = f1_score(y_true, y_pred, pos_label=1, average='binary')
pr_h  = precision_score(y_true, y_pred, pos_label=1, average='binary')
re_h  = recall_score(y_true, y_pred, pos_label=1, average='binary')
f1_n  = f1_score(y_true, y_pred, pos_label=0, average='binary')
pr_n  = precision_score(y_true, y_pred, pos_label=0, average='binary')
re_n  = recall_score(y_true, y_pred, pos_label=0, average='binary')
cm    = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

log(f"\n{'='*55}")
log("📊 최종 평가 결과 (Stacking RF)")
log(f"{'='*55}")
log(f"  Accuracy  : {acc:.4f} ({int(acc*len(test_df))}/{len(test_df)})")
log(f"  F1-Score  : {f1_w:.4f}")
log(f"  Precision : {pr_w:.4f}")
log(f"  Recall    : {re_w:.4f}")
log(f"\n  클래스별 지표")
log(f"  혐오(1) - Precision: {pr_h:.4f} | Recall: {re_h:.4f} | F1: {f1_h:.4f}")
log(f"  정상(0) - Precision: {pr_n:.4f} | Recall: {re_n:.4f} | F1: {f1_n:.4f}")
log(f"\n  혼동 행렬")
log(f"               예측 정상  예측 혐오")
log(f"  실제 정상(0):   {tn:3d}       {fp:3d}    (총 {tn+fp}개)")
log(f"  실제 혐오(1):   {fn:3d}       {tp:3d}    (총 {fn+tp}개)")
log(f"  오분류: {fp+fn}개 (FN:{fn}, FP:{fp})")

fn_cases = test_df[(test_df['labels']==1) & (test_df['pred']==0)]
fp_cases = test_df[(test_df['labels']==0) & (test_df['pred']==1)]

log(f"\n🔴 혐오 미탐지 (FN: {len(fn_cases)}개)")
for _, row in fn_cases.iterrows():
    log(f"  ({row['prob_hate']}%) {row['comments']}")

log(f"\n🟢 정상 오탐 (FP: {len(fp_cases)}개)")
for _, row in fp_cases.iterrows():
    log(f"  ({row['prob_hate']}%) {row['comments']}")

log(f"\n{'='*55}")
log("📊 전체 비교 요약")
log(f"{'='*55}")
log(f"  distilkobert 단독 (기존):              89.00%")
log(f"  3개 앙상블 Soft Voting + AutoML:       90.45%")
log(f"  6개 앙상블 Stacking RF (80% 학습):     95.54%")
log(f"  6개 앙상블 Stacking RF (전체 학습):    {acc*100:.2f}%")
log(f"{'='*55}")
log(f"\n✅ 모든 작업 완료!")
log(f"   stacking_rf_meta.pkl → {META_SAVE_PATH}")
log(f"   로그 파일 → {LOG_PATH}")
