from config import DATA_DIR, MODEL_DIR
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")

MAX_LEN       = 128
BATCH_SIZE    = 16
EPOCHS        = 3
LEARNING_RATE = 2e-5
SAVE_DIR      = MODEL_DIR
os.makedirs(SAVE_DIR, exist_ok=True)

TOP6_MODELS = [
    {"name": "kr-electra",      "model_id": "snunlp/KR-ELECTRA-discriminator"},
    {"name": "klue-bert",       "model_id": "klue/bert-base"},
    {"name": "klue-roberta",    "model_id": "klue/roberta-base"},
    {"name": "multilingual-e5", "model_id": "intfloat/multilingual-e5-small"},
    {"name": "distilkobert",    "model_id": "monologg/distilkobert"},
    {"name": "roberta-ko",      "model_id": "lassl/roberta-ko-small"},
]

csv_file = os.path.join(DATA_DIR, "final_data_v2.csv")
df = pd.read_csv(csv_file, encoding='cp949')
print(f"\n전체 데이터: {len(df)}개")
print(f"label 분포: 혐오(1) {sum(df['label']==1)} / 정상(0) {sum(df['label']==0)}")
print(f"→ 전체 {len(df)}개로 학습 (train/test 분리 없음)\n")

class PrefixDataset(Dataset):
    def __init__(self, model_inputs, labels, tokenizer, max_len):
        self.model_inputs = model_inputs.values
        self.labels       = labels.values
        self.tokenizer    = tokenizer
        self.max_len      = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        encoding = self.tokenizer(
            str(self.model_inputs[item]),
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids':      encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels':         torch.tensor(self.labels[item], dtype=torch.long)
        }

def train_full(model_info):
    name     = model_info['name']
    model_id = model_info['model_id']

    print(f"\n{'='*60}")
    print(f"[{TOP6_MODELS.index(model_info)+1}/6] {name}")
    print(f"   모델: {model_id}")
    print(f"   데이터: {len(df)}개 (전체)")
    print(f"{'='*60}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=2, trust_remote_code=True
        ).to(device)
    except Exception as e:
        print(f"로드 실패: {e}")
        return

    dataset = PrefixDataset(df['model_input'], df['label'], tokenizer, MAX_LEN)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    best_acc   = 0.0
    best_state = None

    model.train()
    for epoch in range(EPOCHS):
        train_loss, train_preds, train_true = 0, [], []

        for batch in tqdm(loader, desc=f"  Epoch {epoch+1}/{EPOCHS}", leave=False):
            optimizer.zero_grad()
            kwargs = {
                'input_ids':      batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'labels':         batch['labels'].to(device),
            }
            outputs = model(**kwargs)
            outputs.loss.backward()
            optimizer.step()

            train_loss += outputs.loss.item()
            train_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            train_true.extend(kwargs['labels'].cpu().numpy())

        avg_loss  = train_loss / len(loader)
        train_acc = accuracy_score(train_true, train_preds)
        train_f1  = f1_score(train_true, train_preds, average='weighted')

        print(f"  Epoch {epoch+1} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")

        if train_acc > best_acc:
            best_acc   = train_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    save_name = f"{name}_final.pt"
    save_path = os.path.join(SAVE_DIR, save_name)
    torch.save(best_state, save_path)
    print(f": {save_name} (Best Train Acc: {best_acc:.4f})")

    del model, tokenizer, best_state
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

for model_info in TOP6_MODELS:
    train_full(model_info)

print(f"\n{'='*60}")
print("저장된 모델 파일")
print(f"{'='*60}")
saved_files = sorted([f for f in os.listdir(SAVE_DIR) if f.endswith('.pt')])
for f in saved_files:
    size = os.path.getsize(os.path.join(SAVE_DIR, f)) / 1024 / 1024
    print(f"  {f} ({size:.1f} MB)")
