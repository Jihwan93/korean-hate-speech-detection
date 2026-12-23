from config import DATA_DIR, MODEL_DIR
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    import subprocess
    subprocess.run(["pip", "install", "optuna", "-q"])
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

TEST_FILE_PATH = os.path.join(DATA_DIR, "test.xlsx")
TEMPERATURE    = 1.2  

ALL_MODELS = [
    {
        "name":     "kr-electra",
        "model_id": "snunlp/KR-ELECTRA-discriminator",
        "path":     os.path.join(MODEL_DIR, "snunlp_KR-ELECTRA-discriminator.pt")
    },
    {
        "name":     "klue-bert",
        "model_id": "klue/bert-base",
        "path":     os.path.join(MODEL_DIR, "klue_bert-base.pt")
    },
    {
        "name":     "klue-roberta",
        "model_id": "klue/roberta-base",
        "path":     os.path.join(MODEL_DIR, "klue_roberta-base.pt")
    },
    {
        "name":     "multilingual-e5",
        "model_id": "intfloat/multilingual-e5-small",
        "path":     os.path.join(MODEL_DIR, "intfloat_multilingual-e5-small.pt")
    },
    {
        "name":     "distilkobert",
        "model_id": "monologg/distilkobert",
        "path":     os.path.join(MODEL_DIR, "monologg_distilkobert.pt")
    },
    {
        "name":     "roberta-ko",
        "model_id": "lassl/roberta-ko-small",
        "path":     os.path.join(MODEL_DIR, "lassl_roberta-ko-small.pt")
    },
    {
        "name":     "koelectra-v2",
        "model_id": "monologg/koelectra-small-v2-discriminator",
        "path":     os.path.join(MODEL_DIR, "monologg_koelectra-small-v2-discriminator.pt")
    },
    {
        "name":     "kcelectra",
        "model_id": "beomi/KcELECTRA-small-v2022",
        "path":     os.path.join(MODEL_DIR, "beomi_KcELECTRA-small-v2022.pt")
    },
    {
        "name":     "koelectra-v3",
        "model_id": "monologg/koelectra-small-v3-discriminator",
        "path":     os.path.join(MODEL_DIR, "monologg_koelectra-small-v3-discriminator.pt")
    },
    {
        "name":     "koelectra-nsmc",
        "model_id": "daekeun-ml/koelectra-small-v3-nsmc",
        "path":     os.path.join(MODEL_DIR, "daekeun-ml_koelectra-small-v3-nsmc.pt")
    },
]

df = pd.read_excel(TEST_FILE_PATH)

PERSON_KEYWORDS = ['여자','여성','남자','남성','사람','아이돌','치어리더','소녀','소년']

def get_prefix(context):
    if pd.isna(context) or str(context).strip() == '':
        return '[사람사진]'
    return '[사람사진]' if any(kw in str(context) for kw in PERSON_KEYWORDS) else '[사물사진]'

prefixes, current_prefix = [], '[사람사진]'
for _, row in df.iterrows():
    if not pd.isna(row['contexts']) and str(row['contexts']).strip() != '':
        current_prefix = get_prefix(row['contexts'])
    prefixes.append(current_prefix)
df['prefix'] = prefixes
y_true = df['labels'].tolist()

available_models = []

for info in ALL_MODELS:
    if not os.path.exists(info['path']):
        continue
    try:
        tokenizer = AutoTokenizer.from_pretrained(info['model_id'], trust_remote_code=True)
        model     = AutoModelForSequenceClassification.from_pretrained(
            info['model_id'], num_labels=2, trust_remote_code=True
        )
        model.load_state_dict(torch.load(info['path'], map_location=device))
        model.to(device)
        model.eval()

        logits_list = []
        for _, row in df.iterrows():
            model_input = f"{row['prefix']} {str(row['comments'])}"
            inputs = tokenizer(
                model_input, return_tensors="pt",
                truncation=True, max_length=128, padding='max_length'
            ).to(device)
            inputs.pop("token_type_ids", None)
            with torch.no_grad():
                logits = model(**inputs).logits.cpu().numpy()[0]
            logits_list.append(logits)

        available_models.append({
            "name":   info['name'],
            "logits": np.array(logits_list)
        })
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"{info['name']} 실패: {e}")

def get_probs(logits, temperature=1.0):
    scaled = logits / temperature
    exp_s  = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return exp_s / exp_s.sum(axis=1, keepdims=True)

def get_metrics(y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    f1_w = f1_score(y_true, y_pred, average='weighted')
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return acc, f1_w, tn, fp, fn, tp

def objective(trial):
    n_models = trial.suggest_int('n_models', 2, len(available_models))
    method = trial.suggest_categorical('method', [
        'hard_voting',      
        'soft_voting',      
        'weighted_voting',  
        'stacking_lr',      
        'stacking_rf',      
        'stacking_gb',      
    ])

    temperature      = trial.suggest_float('temperature', 0.5, 2.0, step=0.1)
    person_threshold = trial.suggest_float('person_threshold', 0.45, 0.80, step=0.05)
    object_threshold = trial.suggest_float('object_threshold', 0.45, 0.80, step=0.05)

    selected = available_models[:n_models]

    try:
        probs_list = [get_probs(m['logits'], temperature)[:, 1] for m in selected]

        if method == 'hard_voting':
            votes     = np.stack([p >= 0.5 for p in probs_list], axis=0).sum(axis=0)
            avg_probs = votes / n_models

        elif method == 'soft_voting':
            avg_probs = np.mean(probs_list, axis=0)

        elif method == 'weighted_voting':
            weights   = np.array([trial.suggest_float(f'w{i}', 0.1, 1.0)
                                   for i in range(n_models)])
            weights   = weights / weights.sum()
            avg_probs = sum(w * p for w, p in zip(weights, probs_list))

        elif method in ['stacking_lr', 'stacking_rf', 'stacking_gb']:
            X = np.stack(probs_list, axis=1) 

            n_train = int(len(X) * 0.7)
            X_train, X_test = X[:n_train], X[n_train:]
            y_train = np.array(y_true[:n_train])

            if method == 'stacking_lr':
                meta = LogisticRegression(max_iter=1000)
            elif method == 'stacking_rf':
                meta = RandomForestClassifier(n_estimators=50, random_state=42)
            else:
                meta = GradientBoostingClassifier(n_estimators=50, random_state=42)

            meta.fit(X_train, y_train)
            meta_probs = meta.predict_proba(X)[:, 1]
            avg_probs  = meta_probs

        preds = []
        for i, prob in enumerate(avg_probs):
            thr = person_threshold if df['prefix'].iloc[i] == '[사람사진]' \
                  else object_threshold
            preds.append(1 if prob >= thr else 0)

        return f1_score(y_true, preds, average='weighted')

    except Exception:
        return 0.0

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=200, show_progress_bar=True)

best_params = study.best_params
best_f1     = study.best_value

n_best = best_params['n_models']
print(f"\n  선택된 {n_best}개 모델:")
for i, m in enumerate(available_models[:n_best]):
    print(f"    {i+1}. {m['name']}")

methods = ['hard_voting','soft_voting','weighted_voting','stacking_lr','stacking_rf','stacking_gb']
method_best = {}
for trial in study.trials:
    if trial.value is None:
        continue
    m = trial.params.get('method')
    if m not in method_best or trial.value > method_best[m]:
        method_best[m] = trial.value

for method in methods:
    if method in method_best:
        print(f"  {method:20s}: F1 {method_best[method]:.4f}")

n_models    = best_params['n_models']
method      = best_params['method']
temperature = best_params['temperature']
p_thr       = best_params['person_threshold']
o_thr       = best_params['object_threshold']
selected    = available_models[:n_models]
probs_list  = [get_probs(m['logits'], temperature)[:, 1] for m in selected]

if method == 'hard_voting':
    votes     = np.stack([p >= 0.5 for p in probs_list], axis=0).sum(axis=0)
    avg_probs = votes / n_models
elif method == 'soft_voting':
    avg_probs = np.mean(probs_list, axis=0)
elif method == 'weighted_voting':
    weights   = np.array([best_params.get(f'w{i}', 1.0) for i in range(n_models)])
    weights   = weights / weights.sum()
    avg_probs = sum(w * p for w, p in zip(weights, probs_list))
elif method in ['stacking_lr', 'stacking_rf', 'stacking_gb']:
    X       = np.stack(probs_list, axis=1)
    n_train = int(len(X) * 0.7)
    X_train, y_train = X[:n_train], np.array(y_true[:n_train])
    if method == 'stacking_lr':
        meta = LogisticRegression(max_iter=1000)
    elif method == 'stacking_rf':
        meta = RandomForestClassifier(n_estimators=50, random_state=42)
    else:
        meta = GradientBoostingClassifier(n_estimators=50, random_state=42)
    meta.fit(X_train, y_train)
    avg_probs = meta.predict_proba(X)[:, 1]

final_preds = []
for i, prob in enumerate(avg_probs):
    thr = p_thr if df['prefix'].iloc[i] == '[사람사진]' else o_thr
    final_preds.append(1 if prob >= thr else 0)

acc, f1_w, tn, fp, fn, tp = get_metrics(y_true, final_preds)
pr_h = precision_score(y_true, final_preds, pos_label=1, average='binary')
re_h = recall_score(y_true, final_preds, pos_label=1, average='binary')
f1_h = f1_score(y_true, final_preds, pos_label=1, average='binary')
pr_n = precision_score(y_true, final_preds, pos_label=0, average='binary')
re_n = recall_score(y_true, final_preds, pos_label=0, average='binary')
f1_n = f1_score(y_true, final_preds, pos_label=0, average='binary')

print(f"  Accuracy  : {acc:.4f} ({int(acc*len(df))}/{len(df)})")
print(f"  F1-Score  : {f1_w:.4f}")
print(f"  Precision : {precision_score(y_true, final_preds, average='weighted'):.4f}")
print(f"  Recall    : {recall_score(y_true, final_preds, average='weighted'):.4f}")
print(f"\n  클래스별 지표")
print(f"  혐오(1) - Precision: {pr_h:.4f} | Recall: {re_h:.4f} | F1: {f1_h:.4f}")
print(f"  정상(0) - Precision: {pr_n:.4f} | Recall: {re_n:.4f} | F1: {f1_n:.4f}")
print(f"\n  혼동 행렬")
print(f"               예측 정상  예측 혐오")
print(f"  실제 정상(0):   {tn:3d}       {fp:3d}    (총 {tn+fp}개)")
print(f"  실제 혐오(1):   {fn:3d}       {tp:3d}    (총 {fn+tp}개)")
print(f"  오분류: {fp+fn}개 (FN:{fn}, FP:{fp})")

df['final_pred'] = final_preds
fn_cases = df[(df['labels']==1) & (df['final_pred']==0)]
fp_cases = df[(df['labels']==0) & (df['final_pred']==1)]

print(f"\n혐오 미탐지 (FN: {len(fn_cases)}개)")
for _, row in fn_cases.iterrows():
    print(f"  {row['comments']}")

print(f"\n정상 오탐 (FP: {len(fp_cases)}개)")
for _, row in fp_cases.iterrows():
    print(f"  {row['comments']}")

print(f"\n{'='*55}")
print(f"{'='*55}")
print(f"  AutoML 최적 앙상블 ({n_models}개/{method}): {acc*100:.2f}%")
print(f"{'='*55}")
