"""
build_index.py — строит три векторных индекса ChromaDB

Коллекции:
  openstack_docs  — документация, specs, release notes
  openstack_bugs  — баг-репорты Launchpad
  openstack_code  — функции и классы из исходного кода

Вход:  openstack_data/chunks.json       (docs + bugs, из preprocess.py)
       openstack_data/code_chunks.json  (code, из collect_code.py)
Выход: ./chroma_db/

Запуск: python build_index.py
"""

import json
import time
from pathlib import Path

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb

# ── настройки ────────────────────────────────────────────────
DATA_DIR   = Path("./openstack_data")
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE  = 256

DOC_TYPES  = {"documentation", "spec", "release_notes"}
BUG_TYPES  = {"bug_report"}
CODE_TYPES = {"code_function", "code_class"}
MAIL_TYPES = {"mailing_list"}

COLLECTIONS = {
    "openstack_docs":  DOC_TYPES,
    "openstack_bugs":  BUG_TYPES,
    "openstack_code":  CODE_TYPES,
    "openstack_mail":  MAIL_TYPES,
}
# ─────────────────────────────────────────────────────────────


def index_collection(
    client: chromadb.PersistentClient,
    embedder: SentenceTransformer,
    name: str,
    chunks: list,
) -> int:
    """Индексирует список чанков в одну коллекцию. Возвращает кол-во добавленных векторов."""
    # Пересоздаём коллекцию
    try:
        client.delete_collection(name)
        print(f"  Удалена существующая коллекция '{name}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

    if not chunks:
        print(f"  ⚠ Нет чанков для коллекции '{name}'")
        return 0

    print(f"  Индексируем {len(chunks):,} чанков → '{name}'...")
    start = time.time()

    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"  {name}", leave=False):
        batch = chunks[i : i + BATCH_SIZE]

        texts = [c["text"] for c in batch]
        ids   = [c["id"]   for c in batch]

        metadatas = []
        for c in batch:
            meta = {
                "project": c.get("project", ""),
                "type":    c.get("type", ""),
                "source":  c.get("source", ""),
            }
            # Дополнительные поля для code-чанков
            if c.get("type") in CODE_TYPES:
                meta["name"]   = c.get("name", "")
                meta["module"] = c.get("module", "")
            metadatas.append(meta)

        embeddings = embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )

    elapsed = time.time() - start
    count   = collection.count()
    print(f"  ✓ '{name}': {count:,} векторов за {elapsed:.0f}с")
    return count


def test_retrieval(client: chromadb.PersistentClient, embedder: SentenceTransformer):
    """Проверочные запросы ко всем трём коллекциям."""
    print()
    print("  Тестирование retrieval...")

    queries = {
        "openstack_docs": "How to resize a Nova instance?",
        "openstack_bugs": "Cinder volume attach iSCSI error",
        "openstack_code": "Keystone token validation function",
        "openstack_mail": "Nova scheduler NoValidHost discussion",
    }

    for col_name, query in queries.items():
        try:
            collection = client.get_collection(col_name)
        except Exception:
            print(f"  ⚠ Коллекция '{col_name}' не найдена")
            continue

        q_emb = embedder.encode(query, normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )

        print(f"\n  [{col_name}] Query: \"{query}\"")
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1 - dist
            name_hint = f" ({meta.get('name', '')})" if meta.get("name") else ""
            print(f"    [{score:.3f}] {meta['project']}/{meta['type']} — {meta['source']}{name_hint}")
            print(f"           {doc[:120].replace(chr(10), ' ')}...")


def main():
    print("=" * 55)
    print(" OpenStack Vector Index Builder (3 коллекции)")
    print("=" * 55)
    print()

    # ── Загрузка данных ──────────────────────────────────────
    all_chunks: list = []

    chunks_path = DATA_DIR / "chunks.json"
    if chunks_path.exists():
        data = json.loads(chunks_path.read_text())
        print(f"  Загружено {len(data):,} чанков из chunks.json")
        all_chunks.extend(data)
    else:
        print("  ⚠ chunks.json не найден — запустите preprocess.py")

    code_path = DATA_DIR / "code_chunks.json"
    if code_path.exists():
        data = json.loads(code_path.read_text())
        print(f"  Загружено {len(data):,} чанков из code_chunks.json")
        all_chunks.extend(data)
    else:
        print("  ⚠ code_chunks.json не найден — запустите collect_code.py")

    mail_path = DATA_DIR / "mailinglist_chunks.json"
    if mail_path.exists():
        data = json.loads(mail_path.read_text())
        print(f"  Загружено {len(data):,} чанков из mailinglist_chunks.json")
        all_chunks.extend(data)
    else:
        print("  ⚠ mailinglist_chunks.json не найден — запустите collect_mailinglist.py")

    if not all_chunks:
        print("\n  Нет данных для индексирования. Выход.")
        return

    print(f"\n  Всего чанков: {len(all_chunks):,}")

    # Распределяем по коллекциям
    by_collection: dict[str, list] = {name: [] for name in COLLECTIONS}
    unmatched = 0

    for chunk in all_chunks:
        chunk_type = chunk.get("type", "")
        placed = False
        for col_name, types in COLLECTIONS.items():
            if chunk_type in types:
                by_collection[col_name].append(chunk)
                placed = True
                break
        if not placed:
            unmatched += 1

    if unmatched:
        print(f"  ⚠ {unmatched} чанков с неизвестным типом — пропущены")

    print()
    for col_name, chunks in by_collection.items():
        print(f"  {col_name:20s} : {len(chunks):,} чанков")
    print()

    # ── Эмбеддинг модель ────────────────────────────────────
    print(f"  Загружаем модель: {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"  Размерность: {embedder.get_sentence_embedding_dimension()}")
    print()

    # ── ChromaDB ─────────────────────────────────────────────
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    total_vectors = 0
    for col_name, chunks in by_collection.items():
        total_vectors += index_collection(client, embedder, col_name, chunks)

    # ── Итоговая статистика ───────────────────────────────────
    print()
    print("  Статистика по коллекциям:")
    for col_name in COLLECTIONS:
        try:
            col = client.get_collection(col_name)
            print(f"    {col_name:20s} : {col.count():,} векторов")
        except Exception:
            print(f"    {col_name:20s} : не создана")

    print(f"\n  Всего векторов: {total_vectors:,}")
    print(f"  Сохранено в: {CHROMA_DIR}/")

    # ── Тест ─────────────────────────────────────────────────
    test_retrieval(client, embedder)

    print()
    print("  ✓ Готово! Запустите agent.py или app.py.")


if __name__ == "__main__":
    main()
