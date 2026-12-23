"""데이터/모델 경로 설정. 환경변수가 없으면 저장소 루트의 data, models 폴더를 사용."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.getenv("DATA_DIR") or os.path.join(ROOT, "data")
MODEL_DIR = os.getenv("MODEL_DIR") or os.path.join(ROOT, "models")
