#!/bin/bash
# =============================================================================
# OpenStack Data Collector
# Собирает: RST docs, specs, release notes из git-репозиториев
# Проекты: Nova, Cinder, Neutron, Keystone
# =============================================================================

set -e

PROJECTS=("nova" "cinder" "neutron" "keystone")
BASE_URL="https://opendev.org/openstack"
DATA_DIR="./openstack_data"
REPOS_DIR="./openstack_repos"

echo "============================================"
echo " OpenStack Data Collector"
echo "============================================"
echo ""

mkdir -p "$DATA_DIR" "$REPOS_DIR"

# --- 1. Клонируем репозитории (только docs, без истории) ---
echo "[1/3] Cloning repositories (shallow, docs only)..."
echo ""

for PROJECT in "${PROJECTS[@]}"; do
    REPO_PATH="$REPOS_DIR/$PROJECT"

    if [ -d "$REPO_PATH" ]; then
        echo "  ✓ $PROJECT already cloned, pulling updates..."
        git -C "$REPO_PATH" pull --quiet
    else
        echo "  → Cloning $PROJECT..."
        git clone --depth=1 --quiet \
            "$BASE_URL/$PROJECT.git" \
            "$REPO_PATH"
    fi

    # Клонируем -specs репо если есть
    SPECS_PATH="$REPOS_DIR/$PROJECT-specs"
    if [ ! -d "$SPECS_PATH" ]; then
        echo "  → Cloning $PROJECT-specs..."
        git clone --depth=1 --quiet \
            "$BASE_URL/$PROJECT-specs.git" \
            "$SPECS_PATH" 2>/dev/null || echo "  ⚠ No specs repo for $PROJECT"
    fi
done

echo ""
echo "[2/3] Extracting RST files..."
echo ""

# --- 2. Собираем RST файлы ---
python3 - <<'PYTHON'
import os
import json
import re
from pathlib import Path

REPOS_DIR = "./openstack_repos"
DATA_DIR = "./openstack_data"
PROJECTS = ["nova", "cinder", "neutron", "keystone"]

def clean_rst(text: str) -> str:
    """Убираем RST-разметку, оставляем читаемый текст"""
    # Убираем директивы .. code-block::, .. note::, etc.
    text = re.sub(r'\.\. \w[\w-]*::.*', '', text)
    # Убираем подчёркивания заголовков (===, ---, ~~~)
    text = re.sub(r'^[=\-~\^#\*]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Убираем :ref:, :doc:, :class: и т.д.
    text = re.sub(r':\w+:`[^`]*`', lambda m: m.group(0).split('`')[1], text)
    # Убираем гиперссылки вида `text <url>`_
    text = re.sub(r'`([^`]+)\s*<[^>]+>`_+', r'\1', text)
    # Убираем строки с только пробелами
    text = re.sub(r'^\s+$', '', text, flags=re.MULTILINE)
    # Схлопываем множественные пустые строки
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def collect_rst_files(repo_path: Path, doc_type: str, project: str) -> list:
    docs = []

    # Ищем RST файлы в нужных папках
    search_dirs = ["doc/source", "specs", "releasenotes/notes"]
    for search_dir in search_dirs:
        target = repo_path / search_dir
        if not target.exists():
            continue

        for rst_file in target.rglob("*.rst"):
            try:
                text = rst_file.read_text(errors="ignore")
                clean = clean_rst(text)

                # Пропускаем слишком короткие файлы
                if len(clean) < 300:
                    continue

                # Определяем тип документа по папке
                rel_path = str(rst_file.relative_to(repo_path))
                if "releasenotes" in rel_path:
                    dtype = "release_notes"
                elif "specs" in str(repo_path) or "specs" in rel_path:
                    dtype = "spec"
                else:
                    dtype = "documentation"

                docs.append({
                    "project": project,
                    "type": dtype,
                    "source": rel_path,
                    "repo": str(repo_path.name),
                    "content": clean,
                    "char_count": len(clean)
                })
            except Exception as e:
                pass

    return docs

all_docs = []
stats = {}

for project in PROJECTS:
    project_docs = []

    # Основное репо
    repo_path = Path(REPOS_DIR) / project
    if repo_path.exists():
        docs = collect_rst_files(repo_path, "documentation", project)
        project_docs.extend(docs)

    # Specs репо
    specs_path = Path(REPOS_DIR) / f"{project}-specs"
    if specs_path.exists():
        docs = collect_rst_files(specs_path, "spec", project)
        project_docs.extend(docs)

    stats[project] = {
        "total": len(project_docs),
        "docs": sum(1 for d in project_docs if d["type"] == "documentation"),
        "specs": sum(1 for d in project_docs if d["type"] == "spec"),
        "release_notes": sum(1 for d in project_docs if d["type"] == "release_notes"),
    }

    all_docs.extend(project_docs)

    # Сохраняем отдельно по проекту
    out_path = Path(DATA_DIR) / f"{project}_docs.json"
    with open(out_path, "w") as f:
        json.dump(project_docs, f, ensure_ascii=False, indent=2)

    print(f"  {project:10s} → {stats[project]['total']:4d} files "
          f"(docs: {stats[project]['docs']}, "
          f"specs: {stats[project]['specs']}, "
          f"notes: {stats[project]['release_notes']})")

# Сохраняем всё вместе
all_path = Path(DATA_DIR) / "all_docs.json"
with open(all_path, "w") as f:
    json.dump(all_docs, f, ensure_ascii=False, indent=2)

total_chars = sum(d["char_count"] for d in all_docs)
print(f"\n  Total: {len(all_docs)} documents, ~{total_chars // 1_000_000}M characters")
print(f"  Saved to: {all_path}")
PYTHON

echo ""
echo "[3/3] Collecting Launchpad bugs..."
echo ""

python3 - <<'PYTHON'
import requests
import json
import time
from pathlib import Path

DATA_DIR = "./openstack_data"
PROJECTS = ["nova", "cinder", "neutron", "keystone"]

# Сколько багов собирать на проект (увеличь до 5000 для полного датасета)
MAX_BUGS_PER_PROJECT = 500

def fetch_bugs(project: str, max_bugs: int) -> list:
    bugs = []
    # Берём исправленные баги — у них есть description + resolution
    url = (
        f"https://api.launchpad.net/1.0/{project}"
        f"?ws.op=searchTasks&status=Fix+Released&ws.size=75"
    )

    while url and len(bugs) < max_bugs:
        try:
            resp = requests.get(
                url,
                headers={"Accept": "application/json"},
                timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"    ⚠ Error fetching {project}: {e}")
            break

        for entry in data.get("entries", []):
            if len(bugs) >= max_bugs:
                break
            try:
                # Получаем детали бага
                bug_url = entry["bug_link"] + "?ws.accept=application/json"
                bug_resp = requests.get(
                    bug_url,
                    headers={"Accept": "application/json"},
                    timeout=15
                )
                bug = bug_resp.json()

                desc = bug.get("description", "") or ""
                if len(desc) < 50:
                    continue

                bugs.append({
                    "project": project,
                    "type": "bug_report",
                    "source": f"launchpad/{project}/bug/{bug['id']}",
                    "bug_id": bug["id"],
                    "title": bug.get("title", ""),
                    "content": f"Title: {bug.get('title', '')}\n\n{desc}",
                    "tags": bug.get("tags", []),
                    "status": entry.get("status", ""),
                    "importance": entry.get("importance", ""),
                    "char_count": len(desc)
                })

                time.sleep(0.2)  # уважаем rate limit Launchpad

            except Exception:
                continue

        url = data.get("next_collection_link")
        print(f"    {project}: {len(bugs)} bugs collected...", end="\r")

    return bugs

all_bugs = []

for project in PROJECTS:
    print(f"  Fetching {project} bugs (max {MAX_BUGS_PER_PROJECT})...")
    bugs = fetch_bugs(project, MAX_BUGS_PER_PROJECT)

    out_path = Path(DATA_DIR) / f"{project}_bugs.json"
    with open(out_path, "w") as f:
        json.dump(bugs, f, ensure_ascii=False, indent=2)

    all_bugs.extend(bugs)
    print(f"  {project:10s} → {len(bugs):4d} bugs saved")

all_path = Path(DATA_DIR) / "all_bugs.json"
with open(all_path, "w") as f:
    json.dump(all_bugs, f, ensure_ascii=False, indent=2)

print(f"\n  Total: {len(all_bugs)} bugs")
print(f"  Saved to: {all_path}")
PYTHON

echo ""
echo "============================================"
echo " Collection complete!"
echo "============================================"
echo ""
echo " Files in $DATA_DIR:"
ls -lh "$DATA_DIR/"
echo ""
echo " Next step: run preprocess.py to chunk documents"
