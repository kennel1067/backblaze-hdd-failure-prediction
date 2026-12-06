"""보고서용 matplotlib 공통 스타일.

- 색은 '정체(identity)'를 따라 고정: 제조사·모델 종류별 색이 그림마다 바뀌지 않게 한다.
- 얇은 선, 옅은 격자, 회색 축, 본문 글자는 검정/회색(시리즈 색으로 글자를 칠하지 않음).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from hddfail import config

# 검증된 기본 범주 팔레트 (순서 고정, 순환 금지)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MFR_COLOR = {"Seagate": SERIES[0], "Toshiba": SERIES[1], "WDC": SERIES[2], "HGST": SERIES[3]}
RULE_COLOR = "#666666"      # Backblaze 규칙 (기준선)은 중립 회색
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c02f30"])

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def setup() -> None:
    """한글 글꼴과 공통 스타일 적용."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if font in names:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "lines.linewidth": 2, "lines.markersize": 5,
        "legend.frameon": False, "legend.labelcolor": INK2,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig, name: str) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png")
