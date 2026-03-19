"""
collect_mailinglist.py — скачивает и парсит архивы openstack-discuss

Правильный URL: .mbox.gz (не .mbox — тот возвращает 404)
Выход: openstack_data/mailinglist_chunks.json

Запуск: python collect_mailinglist.py
"""

import gzip
import json
import mailbox
import os
import re
import tempfile
import time
from datetime import date
from email.header import decode_header as _decode_header
from pathlib import Path

import requests
from tqdm import tqdm

# ── настройки ────────────────────────────────────────────────
DATA_DIR  = Path("./openstack_data")
MBOX_DIR  = DATA_DIR / "mbox"
OUTPUT    = DATA_DIR / "mailinglist_chunks.json"

LIST_NAME  = "openstack-discuss"
START_YEAR = 2022
BASE_URL   = (
    f"https://lists.openstack.org/archives/list"
    f"/{LIST_NAME}@lists.openstack.org/export/{LIST_NAME}.mbox.gz"
)

MIN_BODY   = 150   # символов
MAX_BODY   = 2000  # обрезаем длинные письма

KEYWORDS = {
    "nova", "cinder", "neutron", "keystone", "glance", "swift",
    "scheduler", "compute", "volume", "network", "token", "endpoint",
    "placement", "horizon", "heat", "ironic", "oslo",
    "no valid host", "novalidhost", "attach", "detach", "migrate",
    "evacuate", "live migration", "quota", "flavor", "hypervisor",
}
# ─────────────────────────────────────────────────────────────


def _months_range() -> list[tuple[int, int]]:
    today = date.today()
    months = []
    for year in range(START_YEAR, today.year + 1):
        for month in range(1, 13):
            if year == today.year and month > today.month:
                break
            months.append((year, month))
    return months


def download_month(year: int, month: int) -> bytes | None:
    """Скачивает .mbox.gz за указанный месяц, возвращает bytes или None."""
    import calendar
    last_day = calendar.monthrange(year, month)[1]
    url = (
        f"{BASE_URL}"
        f"?start={year}-{month:02d}-01"
        f"&end={year}-{month:02d}-{last_day}"
    )
    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200 and len(resp.content) > 100:
            return resp.content
    except requests.RequestException:
        pass
    return None


def decode_header(value) -> str:
    if value is None:
        return ""
    try:
        parts = _decode_header(str(value))
        result = []
        for part, enc in parts:
            if isinstance(part, bytes):
                result.append(part.decode(enc or "utf-8", errors="ignore"))
            else:
                result.append(str(part))
        return " ".join(result)
    except Exception:
        return str(value)


def get_body(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                try:
                    charset = part.get_content_charset() or "utf-8"
                    return part.get_payload(decode=True).decode(charset, errors="ignore")
                except Exception:
                    continue
    else:
        try:
            charset = msg.get_content_charset() or "utf-8"
            payload = msg.get_payload(decode=True)
            if payload:
                return payload.decode(charset, errors="ignore")
        except Exception:
            pass
    return ""


def clean_body(text: str) -> str:
    lines, in_sig = [], False
    for line in text.splitlines():
        if line.strip() == "--":
            break
        if line.startswith(">"):
            continue
        if re.match(r'^[-=_*]{4,}\s*$', line):
            continue
        if re.match(r'^On .+wrote:\s*$', line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\S+@\S+\.\S+', '[email]', text)
    return text.strip()


def is_relevant(subject: str, body: str) -> bool:
    text = (subject + " " + body[:500]).lower()
    return any(kw in text for kw in KEYWORDS)


def parse_mbox_gz(raw_gz: bytes, month_label: str, counter: list) -> list:
    """Распаковывает gzip и парсит mbox. Возвращает чанки."""
    try:
        mbox_bytes = gzip.decompress(raw_gz)
    except Exception:
        return []

    # mailbox.mbox() требует путь к файлу, не объект в памяти
    chunks = []
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mbox")
    try:
        os.write(tmp_fd, mbox_bytes)
        os.close(tmp_fd)

        mbox = mailbox.mbox(tmp_path)

        for i, msg in enumerate(mbox):
            try:
                subject  = decode_header(msg.get("subject", ""))
                body_raw = get_body(msg)

                if not body_raw or len(body_raw) < MIN_BODY:
                    continue

                body_clean = clean_body(body_raw)
                if len(body_clean) < MIN_BODY:
                    continue
                if not is_relevant(subject, body_clean):
                    continue

                text = f"Subject: {subject}\n\n{body_clean[:MAX_BODY]}"

                chunks.append({
                    "id":       f"ml_{month_label.replace('-', '')}_{i:05d}",
                    "project":  "openstack",
                    "type":     "mailing_list",
                    "source":   f"openstack-discuss/{month_label}",
                    "subject":  subject,
                    "text":     text,
                    "char_len": len(text),
                })
                counter[0] += 1
            except Exception:
                continue
    finally:
        os.unlink(tmp_path)

    return chunks


def main():
    print("=" * 55)
    print(" OpenStack Mailing List Collector (Python)")
    print(f" Диапазон: {START_YEAR}-01 → сегодня")
    print("=" * 55)
    print()

    DATA_DIR.mkdir(exist_ok=True)
    MBOX_DIR.mkdir(exist_ok=True)

    months = _months_range()
    all_chunks: list = []
    counter   = [0]
    downloaded = 0
    cached     = 0
    failed     = 0

    print(f"[1/2] Скачиваем {len(months)} архивов...")
    print()

    for year, month in tqdm(months, desc="  Загрузка"):
        label     = f"{year}-{month:02d}"
        mbox_path = MBOX_DIR / f"{label}.mbox.gz"

        # Используем кэш
        if mbox_path.exists() and mbox_path.stat().st_size > 100:
            raw = mbox_path.read_bytes()
            cached += 1
        else:
            raw = download_month(year, month)
            if raw:
                mbox_path.write_bytes(raw)
                downloaded += 1
                time.sleep(0.3)
            else:
                failed += 1
                continue

        chunks = parse_mbox_gz(raw, label, counter)
        all_chunks.extend(chunks)

    print()
    print(f"  Скачано: {downloaded}  |  Из кэша: {cached}  |  Ошибок: {failed}")
    print()

    if not all_chunks:
        print("  Нет данных. Проверьте подключение к сети.")
        return

    # Статистика
    print("[2/2] Сохраняем...")
    print()

    stats = {"total": counter[0]}
    print(f"  Всего релевантных писем : {stats['total']:,}")
    avg_len = sum(c["char_len"] for c in all_chunks) / len(all_chunks)
    print(f"  Средняя длина чанка    : {avg_len:.0f} символов")

    OUTPUT.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2))
    size_mb = OUTPUT.stat().st_size / 1_024 / 1_024
    print(f"\n  ✓ Сохранено в {OUTPUT}  ({size_mb:.1f} MB)")
    print(f"  Кэш mbox.gz: {MBOX_DIR}/")


if __name__ == "__main__":
    main()
