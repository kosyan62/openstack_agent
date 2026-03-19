# OpenStack RAG Bot — сборка данных

Сбор данных из Nova, Cinder, Neutron, Keystone для RAG-агента.

## Что собираем

| Источник | Проекты | Формат |
|---|---|---|
| RST документация | nova, cinder, neutron, keystone | git clone → .rst |
| Specs (design docs) | то же + -specs репо | git clone → .rst |
| Release notes | все | releasenotes/notes/*.yaml |
| Launchpad bugs | все | REST API → JSON |

## Быстрый старт

```bash
# 1. Зависимости
pip install -r requirements.txt

# 2. Сбор данных (git clone + Launchpad API)
#    Занимает ~20-40 минут, создаёт openstack_data/
bash collect_openstack.sh

# 3. Нарезка на чанки
python preprocess.py

# 4. Построение векторного индекса
python build_index.py
```

## Структура файлов

```
openstack_data/
├── nova_docs.json       # RST docs + specs + release notes
├── cinder_docs.json
├── neutron_docs.json
├── keystone_docs.json
├── all_docs.json        # всё вместе
├── nova_bugs.json       # Launchpad bugs
├── cinder_bugs.json
├── neutron_bugs.json
├── keystone_bugs.json
├── all_bugs.json
└── chunks.json          # нарезанные чанки (вход для build_index.py)

chroma_db/               # векторная БД (после build_index.py)
openstack_repos/         # git-клоны (можно удалить после сбора)
```

## Формат чанка

```json
{
  "id": "nova_documentation_000042",
  "project": "nova",
  "type": "documentation",
  "source": "doc/source/admin/resize.rst",
  "text": "Resizing an instance changes the flavor...",
  "chunk_n": 2,
  "char_len": 487
}
```

Типы (`type`): `documentation`, `spec`, `release_notes`, `bug_report`

## Настройки

В `collect_openstack.sh`:
- `MAX_BUGS_PER_PROJECT=500` — увеличь до 5000 для полного датасета

В `preprocess.py`:
- `CHUNK_SIZE=512` — размер чанка в символах
- `OVERLAP=64` — перекрытие между чанками

В `build_index.py`:
- `EMBED_MODEL` — модель для эмбеддингов (по умолчанию MiniLM)
