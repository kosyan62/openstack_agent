"""
preprocess.py — нарезает собранные документы на чанки для RAG

Вход:  openstack_data/all_docs.json + all_bugs.json
Выход: openstack_data/chunks.json

Запуск: python preprocess.py
"""

import json
import re
from pathlib import Path

# ── настройки ────────────────────────────────────────────────
DATA_DIR   = Path("./openstack_data")
CHUNK_SIZE = 512    # символов (≈ 128 токенов) — оптимально для retrieval
OVERLAP    = 64     # перекрытие между чанками
MIN_CHUNK  = 100    # выбрасываем слишком короткие чанки
# ─────────────────────────────────────────────────────────────


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Нарезает текст на чанки по параграфам, затем по предложениям.
    Пытается не разрывать смысловые блоки.
    """
    # Сначала делим по двойным переносам (параграфы)
    paragraphs = re.split(r'\n{2,}', text)

    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Если параграф сам по себе больше chunk_size — делим по предложениям
        if len(para) > chunk_size:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            for sent in sentences:
                if len(current) + len(sent) <= chunk_size:
                    current += " " + sent if current else sent
                else:
                    if current and len(current) >= MIN_CHUNK:
                        chunks.append(current.strip())
                    # Начинаем новый чанк с overlap
                    overlap_text = current[-overlap:] if len(current) > overlap else current
                    current = overlap_text + " " + sent if overlap_text else sent
        else:
            if len(current) + len(para) <= chunk_size:
                current += "\n\n" + para if current else para
            else:
                if current and len(current) >= MIN_CHUNK:
                    chunks.append(current.strip())
                overlap_text = current[-overlap:] if len(current) > overlap else current
                current = overlap_text + "\n\n" + para if overlap_text else para

    if current and len(current) >= MIN_CHUNK:
        chunks.append(current.strip())

    return chunks


def process_documents(docs: list) -> list:
    """Превращает документы в чанки с метаданными"""
    chunks = []
    skipped = 0

    for doc in docs:
        content = doc.get("content", "").strip()
        if len(content) < MIN_CHUNK:
            skipped += 1
            continue

        parts = split_into_chunks(content, CHUNK_SIZE, OVERLAP)

        for i, part in enumerate(parts):
            if len(part) < MIN_CHUNK:
                continue

            chunk_id = f"{doc['project']}_{doc['type']}_{len(chunks):06d}"

            chunks.append({
                "id":       chunk_id,
                "project":  doc["project"],
                "type":     doc["type"],       # documentation / spec / release_notes / bug_report
                "source":   doc["source"],
                "text":     part,
                "chunk_n":  i,
                "char_len": len(part),
            })

    return chunks, skipped


def main():
    print("=" * 50)
    print(" OpenStack Data Preprocessor")
    print("=" * 50)
    print()

    all_items = []

    # Загружаем docs
    docs_path = DATA_DIR / "all_docs.json"
    if docs_path.exists():
        docs = json.loads(docs_path.read_text())
        print(f"  Loaded {len(docs):,} documents from all_docs.json")
        all_items.extend(docs)
    else:
        print("  ⚠ all_docs.json not found — run collect_openstack.sh first")

    # Загружаем bugs
    bugs_path = DATA_DIR / "all_bugs.json"
    if bugs_path.exists():
        bugs = json.loads(bugs_path.read_text())
        print(f"  Loaded {len(bugs):,} bugs from all_bugs.json")
        all_items.extend(bugs)
    else:
        print("  ⚠ all_bugs.json not found")

    if not all_items:
        print("\n  Nothing to process. Exiting.")
        return

    print(f"\n  Total items: {len(all_items):,}")
    print(f"  Chunking (size={CHUNK_SIZE}, overlap={OVERLAP})...")
    print()

    chunks, skipped = process_documents(all_items)

    # Статистика по типам
    from collections import Counter
    by_type    = Counter(c["type"]    for c in chunks)
    by_project = Counter(c["project"] for c in chunks)

    print("  By type:")
    for t, n in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"    {t:20s} {n:6,} chunks")

    print("\n  By project:")
    for p, n in sorted(by_project.items(), key=lambda x: -x[1]):
        print(f"    {p:12s} {n:6,} chunks")

    avg_len = sum(c["char_len"] for c in chunks) / len(chunks)
    print(f"\n  Total chunks : {len(chunks):,}")
    print(f"  Skipped      : {skipped:,} (too short)")
    print(f"  Avg length   : {avg_len:.0f} chars")

    # Сохраняем
    out_path = DATA_DIR / "chunks.json"
    out_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))
    print(f"\n  ✓ Saved to {out_path}")
    print(f"    Size: {out_path.stat().st_size / 1_024 / 1_024:.1f} MB")

    # Сохраняем маленький сэмпл для проверки
    sample_path = DATA_DIR / "chunks_sample.json"
    sample = chunks[:50]
    sample_path.write_text(json.dumps(sample, ensure_ascii=False, indent=2))
    print(f"    Sample (50 chunks) → {sample_path}")


if __name__ == "__main__":
    main()
