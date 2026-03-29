"""
db.py
=====
Persist extracted receipt data in SQLite + JSON files.
"""

import os
import json
import uuid
import sqlite3
from datetime import datetime
from typing import Optional

DB_PATH  = os.path.join(os.path.dirname(__file__), "receipts.db")
JSON_DIR = os.path.join(os.path.dirname(__file__), "json_records")
os.makedirs(JSON_DIR, exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS receipts (
                id          TEXT PRIMARY KEY,
                filename    TEXT,
                vendor      TEXT,
                date        TEXT,
                total       TEXT,
                items       TEXT,
                prices      TEXT,
                raw_json    TEXT,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


def save_receipt(extraction_result: dict, filename: str = "") -> str:
    init_db()
    receipt_id = str(uuid.uuid4())

    record = {
        "id":         receipt_id,
        "filename":   filename,
        "vendor":     extraction_result.get("vendor", ""),
        "date":       extraction_result.get("date", ""),
        "total":      extraction_result.get("total", ""),
        "items":      json.dumps(extraction_result.get("items", [])),
        "prices":     json.dumps(extraction_result.get("prices", [])),
        "raw_json":   json.dumps(extraction_result),
        "created_at": datetime.utcnow().isoformat(),
    }

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO receipts (id, filename, vendor, date, total, items, prices, raw_json, created_at)
            VALUES (:id, :filename, :vendor, :date, :total, :items, :prices, :raw_json, :created_at)
        """, record)
        conn.commit()

    json_path = os.path.join(JSON_DIR, f"{receipt_id}.json")
    with open(json_path, "w") as f:
        json.dump({**record,
                   "items": extraction_result.get("items", []),
                   "prices": extraction_result.get("prices", [])}, f, indent=2)

    return receipt_id


def get_receipt(receipt_id: str) -> Optional[dict]:
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM receipts WHERE id = ?", (receipt_id,)
        ).fetchone()
    if row is None:
        return None
    return _deserialize(dict(row))


def list_receipts(limit: int = 50) -> list:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM receipts ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_deserialize(dict(r)) for r in rows]


def search_receipts(vendor: str = "", min_total: float = 0.0) -> list:
    init_db()
    query = "SELECT * FROM receipts WHERE 1=1"
    params = []
    if vendor:
        query += " AND LOWER(vendor) LIKE ?"
        params.append(f"%{vendor.lower()}%")
    query += " ORDER BY created_at DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    results = [_deserialize(dict(r)) for r in rows]

    if min_total > 0:
        def parse_total(r):
            try:
                return float(r["total"].replace("$", "").replace(",", "").strip())
            except Exception:
                return 0.0
        results = [r for r in results if parse_total(r) >= min_total]

    return results


def _deserialize(row: dict) -> dict:
    for field in ("items", "prices"):
        try:
            row[field] = json.loads(row[field])
        except Exception:
            row[field] = []
    return row


if __name__ == "__main__":
    init_db()
    rid = save_receipt({
        "vendor": "Test Café",
        "date": "2024-03-15",
        "total": "$12.50",
        "items": ["Coffee", "Muffin"],
        "prices": ["$3.50", "$2.75"],
    }, filename="test_receipt.jpg")
    print("Saved:", rid)
    print("Fetched:", json.dumps(get_receipt(rid), indent=2))
