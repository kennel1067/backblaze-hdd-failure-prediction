"""디스크 모델명 정리와 분석 대상(3.5인치 HDD 데이터 디스크) 판별."""

# 같은 모델인데 표기가 다른 경우 → 하나로 통일
MODEL_ALIASES = {
    "WUH721816ALE6L4": "WDC WUH721816ALE6L4",
    "Hitachi HDS5C4040ALE630": "HGST HDS5C4040ALE630",
}

# 2.5인치 부팅용 HDD: 데이터 디스크와 쓰임새가 달라 제외 (Backblaze도 별도 집계)
BOOT_HDD_MODELS = {
    "ST500LM012 HN",
    "ST500LM021",
    "ST500LM030",
    "ST1000LM024 HN",
    "TOSHIBA MQ01ABF050",
    "TOSHIBA MQ01ABF050M",
    "WDC WD5000LPVX",
    "WDC WD5000LPCX",
    "WDC WD5000BPKT",
}

MANUFACTURERS = ("Seagate", "Toshiba", "WDC", "HGST")


def normalize_model(model: str) -> str:
    m = " ".join(str(model).split())
    return MODEL_ALIASES.get(m, m)


def manufacturer(model: str) -> str | None:
    """3.5인치 HDD 데이터 디스크면 제조사명, 아니면(SSD·부팅용 등) None."""
    m = normalize_model(model)
    if m in BOOT_HDD_MODELS:
        return None
    if m.startswith("ST") and "SSD" not in m.upper():
        return "Seagate"
    if m.startswith("TOSHIBA "):
        return "Toshiba"
    if m.startswith("WDC WUH") or m.startswith("WDC WD60"):
        return "WDC"
    if m.startswith("HGST "):
        return "HGST"
    return None
