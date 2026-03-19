"""
agent.py — OpenStack Fusion RAG Agent с Reciprocal Rank Fusion

Использование:
    from agent import OpenStackFusionAgent
    agent = OpenStackFusionAgent()
    result = agent.ask("Why does Nova raise NoValidHost?")
    print(result["answer"])
"""

import concurrent.futures

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
import chromadb

# ── настройки ────────────────────────────────────────────────
CHROMA_DIR  = "./chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LLM_GPU = "Qwen/Qwen2.5-1.5B-Instruct"  # 4-bit ~1GB — влезает в 4GB VRAM
LLM_CPU = "Qwen/Qwen2.5-1.5B-Instruct"

TOP_K      = 5   # кол-во результатов из каждой коллекции
TOP_FINAL  = 5   # кол-во результатов после RRF для контекста
RRF_K      = 60  # константа в формуле RRF
# ─────────────────────────────────────────────────────────────

TYPE_EMOJI = {
    "documentation":  "📄 Documentation",
    "spec":           "📄 Documentation",
    "release_notes":  "📄 Documentation",
    "bug_report":     "🐛 Bug Report",
    "code_function":  "💻 Source Code",
    "code_class":     "💻 Source Code",
    "mailing_list":   "✉️ Mailing List",
}

SYSTEM_PROMPT = """You are an expert on OpenStack internals. Answer questions about Nova, Cinder, Neutron, and Keystone accurately and concisely. Use the provided context from documentation, bug reports, and source code. If the context doesn't contain enough information, say so clearly."""


class OpenStackFusionAgent:
    def __init__(self):
        print("  Инициализация OpenStackFusionAgent...")

        # Embeddings на CPU — освобождаем VRAM для LLM
        self.embedder = SentenceTransformer(EMBED_MODEL, device="cpu")

        # ChromaDB
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self._collections: dict = {}
        for name in ("openstack_docs", "openstack_bugs", "openstack_code", "openstack_mail"):
            try:
                self._collections[name] = self.client.get_collection(name)
                count = self._collections[name].count()
                print(f"    {name}: {count:,} векторов")
            except Exception:
                print(f"    ⚠ Коллекция '{name}' не найдена — запустите build_index.py")

        # LLM
        use_gpu = torch.cuda.is_available()
        model_id = LLM_GPU if use_gpu else LLM_CPU
        dtype    = torch.float16 if use_gpu else torch.float32

        print(f"  Загружаем LLM: {model_id} ({'GPU' if use_gpu else 'CPU'})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if use_gpu:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                quantization_config=bnb_config,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.float32,
            )
        self.pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            max_new_tokens=512,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        print("  ✓ Агент готов.")

    # ── Retrieval ───────────────────────────────────────────

    def _query_collection(self, col_name: str, query_emb: list, top_k: int) -> list:
        """Запрос к одной коллекции. Возвращает список hit-словарей."""
        col = self._collections.get(col_name)
        if col is None:
            return []

        count = col.count()
        if count == 0:
            return []

        try:
            results = col.query(
                query_embeddings=[query_emb],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "collection": col_name,
                "text":       doc,
                "type":       meta.get("type", ""),
                "source":     meta.get("source", ""),
                "name":       meta.get("name", ""),
                "sim_score":  float(1 - dist),
            })
        return hits

    def _reciprocal_rank_fusion(
        self,
        docs_hits: list,
        bugs_hits: list,
        code_hits: list,
        mail_hits: list,
    ) -> list:
        """
        Применяет RRF по четырём спискам.
        score += 1 / (RRF_K + rank + 1)  для каждой коллекции независимо.
        Возвращает единый список, отсортированный по rrf_score убыванию.
        """
        scores: dict[str, dict] = {}

        for prefix, hits in (
            ("docs", docs_hits),
            ("bugs", bugs_hits),
            ("code", code_hits),
            ("mail", mail_hits),
        ):
            for rank, hit in enumerate(hits):
                key = f"{prefix}::{hit['source']}::{hit.get('name', '')}::{hit['text'][:80]}"
                entry = scores.setdefault(key, {**hit, "rrf_score": 0.0})
                entry["rrf_score"] += 1.0 / (RRF_K + rank + 1)

        return sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)

    def retrieve(self, query: str) -> dict:
        """Параллельный поиск по четырём коллекциям + RRF."""
        query_emb = self.embedder.encode(query, normalize_embeddings=True).tolist()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            fut_docs = executor.submit(self._query_collection, "openstack_docs", query_emb, TOP_K)
            fut_bugs = executor.submit(self._query_collection, "openstack_bugs", query_emb, TOP_K)
            fut_code = executor.submit(self._query_collection, "openstack_code", query_emb, TOP_K)
            fut_mail = executor.submit(self._query_collection, "openstack_mail", query_emb, TOP_K)

            docs_hits = fut_docs.result()
            bugs_hits = fut_bugs.result()
            code_hits = fut_code.result()
            mail_hits = fut_mail.result()

        fused = self._reciprocal_rank_fusion(docs_hits, bugs_hits, code_hits, mail_hits)
        top   = fused[:TOP_FINAL]

        return {
            "top":  top,
            "docs": docs_hits,
            "bugs": bugs_hits,
            "code": code_hits,
            "mail": mail_hits,
        }

    # ── Context building ────────────────────────────────────

    def _format_context(self, hits: list) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            label = TYPE_EMOJI.get(h["type"], "📄 Documentation")
            header = f"[{i}] {label} | {h['source']}"
            if h.get("name"):
                header += f" | {h['name']}()"
            parts.append(f"{header}\n{h['text']}")
        return "\n\n---\n\n".join(parts)

    # ── Generation ──────────────────────────────────────────

    def _generate(self, query: str, context: str) -> str:
        # apply_chat_template работает для обоих моделей (Mistral и Qwen)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        output = self.pipe(prompt)[0]["generated_text"]
        # Убираем промпт из ответа (pipeline возвращает prompt + generated)
        if output.startswith(prompt):
            output = output[len(prompt):]
        return output.strip()

    # ── Public API ──────────────────────────────────────────

    def ask(self, query: str) -> dict:
        """
        Основной метод. Возвращает:
        {
            "answer": str,
            "sources": [{"type", "source", "name", "rrf_score", "sim_score"}, ...],
            "per_collection": {"docs": [...], "bugs": [...], "code": [...]}
        }
        """
        retrieved = self.retrieve(query)
        top_hits  = retrieved["top"]

        context = self._format_context(top_hits)
        answer  = self._generate(query, context)

        sources = [
            {
                "type":      h["type"],
                "source":    h["source"],
                "name":      h.get("name", ""),
                "rrf_score": round(h["rrf_score"], 6),
                "sim_score": round(h["sim_score"], 4),
            }
            for h in top_hits
        ]

        return {
            "answer":  answer,
            "sources": sources,
            "per_collection": {
                "docs": retrieved["docs"],
                "bugs": retrieved["bugs"],
                "code": retrieved["code"],
                "mail": retrieved["mail"],
            },
        }


# ── CLI ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    agent = OpenStackFusionAgent()
    print()

    if len(sys.argv) > 1:
        # python agent.py "your question here"
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "Why does Nova raise NoValidHost error?",
            "How does Cinder volume attachment work with iSCSI?",
            "Where in the code does Keystone validate tokens?",
        ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print("=" * 60)
        result = agent.ask(q)
        print(result["answer"])
        print("\nИсточники:")
        for s in result["sources"]:
            emoji = TYPE_EMOJI.get(s["type"], "📄")
            print(f"  {emoji} [{s['rrf_score']:.4f}] {s['source']}" +
                  (f" — {s['name']}()" if s["name"] else ""))
