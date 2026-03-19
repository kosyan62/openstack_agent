"""
collect_code.py — извлекает Python-функции и классы из репозиториев OpenStack через AST

Вход:  ./openstack_repos/{project}/
Выход: openstack_data/code_chunks.json

Запуск: python collect_code.py
"""

import ast
import json
import textwrap
from pathlib import Path

from tqdm import tqdm

# ── настройки ────────────────────────────────────────────────
REPOS_DIR  = Path("./openstack_repos")
DATA_DIR   = Path("./openstack_data")
OUTPUT     = DATA_DIR / "code_chunks.json"
PROJECTS   = ["nova", "cinder", "neutron", "keystone"]

MIN_CHARS  = 100  # короче — выбрасываем

SKIP_DIRS  = {"tests", "test", "migrations", "alembic"}
# ─────────────────────────────────────────────────────────────


def should_skip(path: Path) -> bool:
    """True если файл нужно пропустить."""
    # Файл начинается с test_
    if path.name.startswith("test_"):
        return True
    # Любой родительский каталог в списке исключений
    for part in path.parts:
        if part in SKIP_DIRS:
            return True
    return False


def path_to_module(py_file: Path, repo_root: Path) -> str:
    """Превращает путь файла в dot-нотацию модуля: nova/compute/manager.py → nova.compute.manager"""
    rel = py_file.relative_to(repo_root)
    return ".".join(rel.with_suffix("").parts)


def extract_chunks(py_file: Path, repo_root: Path, project: str, counter: list) -> list:
    """Парсит один .py файл и возвращает чанки функций/классов."""
    try:
        source = py_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    module = path_to_module(py_file, repo_root)
    source_rel = str(py_file.relative_to(repo_root.parent))  # nova/compute/manager.py
    lines = source.splitlines()

    chunks = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        # Берём только верхний уровень и методы (не вложенные функции внутри функций)
        # ast.walk() обходит всё дерево — фильтрация по parent невозможна без доп. обхода,
        # но для наших целей достаточно брать все функции/классы
        chunk_type = "code_class" if isinstance(node, ast.ClassDef) else "code_function"

        line_start = node.lineno
        line_end   = node.end_lineno if hasattr(node, "end_lineno") else node.lineno

        # Извлекаем исходный код узла
        node_lines = lines[line_start - 1 : line_end]
        code = "\n".join(node_lines)

        # Убираем лишние отступы (нормализуем)
        code = textwrap.dedent(code)

        if len(code) < MIN_CHARS:
            continue

        # Docstring
        docstring = ast.get_docstring(node) or ""

        # Текст для эмбеддинга
        text = f"# {module}.{node.name}\n\n{docstring}\n\n{code}" if docstring else \
               f"# {module}.{node.name}\n\n{code}"

        chunk_id = f"{project}_code_{counter[0]:06d}"
        counter[0] += 1

        chunks.append({
            "id":         chunk_id,
            "project":    project,
            "type":       chunk_type,
            "source":     source_rel,
            "module":     module,
            "name":       node.name,
            "line_start": line_start,
            "line_end":   line_end,
            "text":       text,
            "char_len":   len(text),
        })

    return chunks


def collect_project(project: str, counter: list) -> list:
    """Собирает все чанки кода из одного проекта."""
    repo_root = REPOS_DIR / project

    if not repo_root.exists():
        print(f"  ⚠ Репозиторий не найден: {repo_root}")
        return []

    py_files = [
        p for p in repo_root.rglob("*.py")
        if not should_skip(p)
    ]

    print(f"  {project}: {len(py_files):,} .py файлов")

    chunks = []
    for py_file in tqdm(py_files, desc=f"  {project}", leave=False):
        chunks.extend(extract_chunks(py_file, repo_root, project, counter))

    return chunks


def main():
    print("=" * 55)
    print(" OpenStack Code Extractor (AST)")
    print("=" * 55)
    print()

    DATA_DIR.mkdir(exist_ok=True)

    all_chunks = []
    counter = [0]  # изменяемый счётчик, передаётся по ссылке

    for project in PROJECTS:
        project_chunks = collect_project(project, counter)
        print(f"    → {len(project_chunks):,} чанков кода")
        print()
        all_chunks.extend(project_chunks)

    if not all_chunks:
        print("  Чанки не собраны. Проверьте пути к репозиториям.")
        return

    # Статистика
    func_count  = sum(1 for c in all_chunks if c["type"] == "code_function")
    class_count = sum(1 for c in all_chunks if c["type"] == "code_class")
    avg_len     = sum(c["char_len"] for c in all_chunks) / len(all_chunks)

    print(f"  Итого чанков : {len(all_chunks):,}")
    print(f"  Функций      : {func_count:,}")
    print(f"  Классов      : {class_count:,}")
    print(f"  Средняя длина: {avg_len:.0f} символов")

    OUTPUT.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2))
    size_mb = OUTPUT.stat().st_size / 1_024 / 1_024
    print(f"\n  ✓ Сохранено в {OUTPUT}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
