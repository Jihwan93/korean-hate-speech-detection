from config import MODEL_DIR
import torch
import torch.nn.functional as F
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSequenceClassification
from ultralytics import YOLO
from PIL import Image
from deep_translator import GoogleTranslator
import numpy as np
import pickle
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# AutoML로 최적화된 최종 파라미터 설정
TEMPERATURE      = 0.8
PERSON_THRESHOLD = 0.80
OBJECT_THRESHOLD = 0.50

META_PATH   = os.path.join(MODEL_DIR, "stacking_rf_meta.pkl")

MODEL_PATHS = [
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

blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip_model     = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large"
).to(device)

yolo_model = YOLO("yolov8n.pt")

translator = GoogleTranslator(source='en', target='ko')

ensemble_models = []

for info in MODEL_PATHS:
    if not os.path.exists(info['path']):
        continue
    tok = AutoTokenizer.from_pretrained(info['model_id'], trust_remote_code=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        info['model_id'], num_labels=2, trust_remote_code=True
    )
    mdl.load_state_dict(torch.load(info['path'], map_location=device))
    mdl.to(device)
    mdl.eval()
    ensemble_models.append({"name": info['name'], "tokenizer": tok, "model": mdl})

if not os.path.exists(META_PATH):
    exit()

with open(META_PATH, 'rb') as f:
    meta_model = pickle.load(f)

# YOLOv8n 사람 감지 및 Prefix 결정
def has_person_in_image(image_path: str) -> bool:
    results = yolo_model(image_path, verbose=False)
    for box in results[0].boxes:
        if int(box.cls) == 0:
            return True
    return False


def stacking_predict(model_input: str, prefix: str) -> tuple:
    model_probs = []

    for em in ensemble_models:
        inputs = em['tokenizer'](
            model_input,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding='max_length'
        ).to(device)
        inputs.pop("token_type_ids", None)

        with torch.no_grad():
            logits    = em['model'](**inputs).logits
            probs     = F.softmax(logits, dim=1)   
            prob_hate = probs[0][1].item()

        model_probs.append(prob_hate)

    X_raw       = np.array(model_probs)
    prob_clip   = np.clip(X_raw, 1e-7, 1-1e-7)
    logit_vals  = np.log(prob_clip / (1 - prob_clip))            
    scaled_vals = 1 / (1 + np.exp(-logit_vals / TEMPERATURE)) 

    # Stacking RF 메타모델 최종 판별 
    X           = scaled_vals.reshape(1, -1)
    meta_prob   = meta_model.predict_proba(X)[0][1]             
    prob_hate   = float(meta_prob)
    prob_norm   = 1.0 - prob_hate
    threshold = PERSON_THRESHOLD if prefix == '[사람사진]' else OBJECT_THRESHOLD
    pred      = 1 if prob_hate >= threshold else 0

    return pred, prob_hate, prob_norm, model_probs


def run_test():
    while True:
        img_path = input("\n사진 경로 입력: ").strip('"').strip("'")
        if img_path.lower() == 'q':
            break
        if not os.path.exists(img_path):
            continue

        try:
            image = Image.open(img_path).convert('RGB')
            blip_inputs = blip_processor(image, return_tensors="pt").to(device)
            # BLIP-Large 이미지 캡셔닝 및 한국어 번역
            out         = blip_model.generate(
                **blip_inputs,
                max_new_tokens=40,
                num_beams=5,
                repetition_penalty=1.5
            )
            eng_desc = blip_processor.decode(out[0], skip_special_tokens=True)
            kor_desc = translator.translate(eng_desc)
            print(f"이미지 설명: {kor_desc}")

            person_detected = has_person_in_image(img_path)
            prefix          = "[사람사진]" if person_detected else "[사물사진]"
            threshold       = PERSON_THRESHOLD if person_detected else OBJECT_THRESHOLD
            print(f"YOLO: {'사람 감지됨' if person_detected else '사람 없음'} → {prefix} (임계값: {threshold})")

            comment = input("댓글 입력: ")
            if comment.lower() == 'q':
                break

            model_input                           = f"{prefix} {comment}"
            pred, prob_hate, prob_norm, indiv_probs = stacking_predict(model_input, prefix)

            result     = "비하/혐오 (악플)" if pred == 1 else "정상 표현"
            confidence = prob_hate * 100 if pred == 1 else prob_norm * 100

            print(f"\n{'='*50}")
            print(f"결과: {result}")
            print(f"확신도: {confidence:.2f}%")
            print(f"혐오 확률: {prob_hate*100:.2f}% / 정상 확률: {prob_norm*100:.2f}%")
            print(f"\n   모델별 혐오 확률 (Stacking 입력값):")
            for em, p in zip(ensemble_models, indiv_probs):
                print(f"   - {em['name']:22s}: {p*100:.2f}%")
            print(f"   Stacking RF 최종 확률: {prob_hate*100:.2f}%")
            print(f"   적용 임계값:           {threshold}")
            print(f"{'='*50}")

        except Exception as e:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    run_test()
