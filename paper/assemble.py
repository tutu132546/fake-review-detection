"""把各章 Markdown 拼成论文初稿 paper/论文初稿.md。

用法：python paper/assemble.py
各章源文件仍是唯一的修改位置；初稿由本脚本重新生成，不要直接改初稿。
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent

# (源文件, 标题降级层数)
PARTS = [
    ("paper/ch0_abstract.md", 0),
    ("paper/ch1_introduction.md", 0),
    ("paper/ch2_related_work.md", 0),
    ("paper/ch3_datasets_and_preprocessing.md", 0),
    ("docs/chapter4_feature_engineering.md", 0),
    ("# 第 5 章 实验结果", None),
    ("paper/5.1_检测与解释检验.md", 1),
    ("paper/ch5_2_main_comparison.md", 1),
    ("paper/ch5_3_explanation_guided_evasion.md", 1),
    ("paper/ch6_conclusion.md", 0),
]

# 只供组内核对、不进入正文的小节标题
INTERNAL_SECTIONS = {"版本与待合稿事项"}

HEADER = (
    "# 可解释无监督水军检测的检验：活跃度捷径、反事实解释与规避\n\n"
    "> 本文件由 `python paper/assemble.py` 从各章源文件生成，请修改源文件后重新生成。"
    "参考文献暂按章编号，表号暂未统一，均在终审时处理。\n"
)


def drop_internal(text: str) -> str:
    out, skip, skip_level = [], False, 0
    for line in text.splitlines():
        m = re.match(r"^(#+)\s+(.*)$", line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            if skip and level <= skip_level:
                skip = False
            if title in INTERNAL_SECTIONS:
                skip, skip_level = True, level
                continue
        if not skip:
            out.append(line)
    return "\n".join(out)


def demote(text: str, n: int) -> str:
    if n == 0:
        return text
    return re.sub(r"^(#+)(\s)", lambda m: "#" * (len(m.group(1)) + n) + m.group(2),
                  text, flags=re.M)


def build() -> str:
    chunks = [HEADER]
    for src, n in PARTS:
        if n is None:
            chunks.append(src + "\n")
            continue
        text = (ROOT / src).read_text(encoding="utf-8")
        chunks.append(demote(drop_internal(text), n).strip() + "\n")
    return "\n---\n\n".join(chunks)


if __name__ == "__main__":
    out = ROOT / "paper" / "论文初稿.md"
    out.write_text(build(), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
