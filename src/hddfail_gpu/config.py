"""GPU 판 설정: hddfail.config 를 그대로 쓰되, 결과는 results_gpu/ 에 따로 저장한다
(CPU 판 결과 results/ 를 덮어쓰지 않도록). 데이터(data/)·전처리 캐시(data/processed/)는 함께 쓴다."""
from hddfail.config import *  # noqa: F401,F403
from hddfail.config import ROOT

RESULTS_DIR = ROOT / "results_gpu"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
