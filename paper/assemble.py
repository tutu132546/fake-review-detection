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
    ("paper/ch5_4_fusion.md", 1),
    ("paper/ch6_conclusion.md", 0),
]

# 只供组内核对、不进入正文的小节标题
INTERNAL_SECTIONS = {"版本与待合稿事项"}

HEADER = (
    "# 可解释无监督水军检测的检验：活跃度捷径、反事实解释与规避\n\n"
    "> 本文件由 `python paper/assemble.py` 从各章源文件生成，请修改源文件后重新生成。"
    "参考文献在生成时按首次引用顺序统一编号；各章源文件仍保留本章编号。\n"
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


REF_HEAD = re.compile(r"^#+\s*参考文献\s*$", re.M)
REF_ITEM = re.compile(r"^\[(\d+)\]\s+(.+)$", re.M)
CITE = re.compile(r"\[(\d+)\](?!\()")


def ref_key(entry: str) -> str:
    """以题名识别同一篇文献：取作者后第一个句点到文献类型标识之间的文字。"""
    m = re.search(r"\.\s(.+?)\[[A-Z]+\]", entry)
    title = m.group(1) if m else entry
    return re.sub(r"[^0-9a-z]", "", title.lower())


def split_refs(text: str):
    """拆出本章参考文献（位于章末），返回正文与 {本章编号: 条目}。"""
    m = REF_HEAD.search(text)
    if not m:
        return text, {}
    body, tail = text[: m.start()], text[m.end():]
    return body, {int(n): e.strip() for n, e in REF_ITEM.findall(tail)}


def build() -> str:
    chunks, entries, order = [HEADER], {}, []
    for src, n in PARTS:
        if n is None:
            chunks.append(src + "\n")
            continue
        text = (ROOT / src).read_text(encoding="utf-8")
        body, refs = split_refs(drop_internal(text))
        local = {}
        for num, entry in refs.items():
            key = ref_key(entry)
            entries.setdefault(key, entry)
            local[num] = key

        def renumber(m, local=local, src=src):
            num = int(m.group(1))
            if num not in local:
                raise ValueError(f"{src}: 正文引用 [{num}] 不在本章参考文献中")
            key = local[num]
            if key not in order:
                order.append(key)
            return f"[{order.index(key) + 1}]"

        if local:
            body = CITE.sub(renumber, body)
        chunks.append(demote(body, n).strip() + "\n")
    # 列出但正文未引用的条目排在最后
    for key in entries:
        if key not in order:
            order.append(key)
    chunks.append("# 参考文献\n\n" + "\n\n".join(
        f"[{i}] {entries[k]}" for i, k in enumerate(order, 1)) + "\n")
    return "\n---\n\n".join(chunks)


if __name__ == "__main__":
    out = ROOT / "paper" / "论文初稿.md"
    out.write_text(build(), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
