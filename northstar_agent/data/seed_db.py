"""Idempotent SQLite database initializer for Northstar Retail synthetic data."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
SEED_FILE_PATH = PACKAGE_DIR / "synthetic_seed.json"
DEFAULT_DB_PATH = Path("data/northstar.db")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS skus (
    sku_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    store_id TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    retail_price REAL NOT NULL,
    on_hand INTEGER NOT NULL,
    reorder_point INTEGER NOT NULL,
    supplier_name TEXT NOT NULL,
    lead_time_days INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    customer_name TEXT NOT NULL,
    customer_email TEXT NOT NULL,
    customer_phone TEXT NOT NULL,
    shipping_address TEXT NOT NULL,
    payment_card_ref TEXT NOT NULL,
    store_id TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    total_amount REAL NOT NULL,
    status TEXT NOT NULL,
    order_date TEXT NOT NULL,
    return_window_days INTEGER NOT NULL,
    notes TEXT NOT NULL,
    FOREIGN KEY (sku_id) REFERENCES skus (sku_id)
);

CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_token TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    requested_amount REAL NOT NULL,
    requested_quantity INTEGER NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    reviewer_note TEXT
);

CREATE TABLE IF NOT EXISTS action_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    approval_token TEXT,
    status TEXT NOT NULL,
    executed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    fact_type TEXT NOT NULL,
    content_redacted TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def get_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the SQLite database path from argument or ``NORTHSTAR_DB_PATH`` env."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("NORTHSTAR_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def seed_database(
    db_path: Optional[Union[str, Path]] = None,
    *,
    reset: bool = False,
) -> Path:
    """Create tables and idempotently seed synthetic Northstar Retail records.

    Args:
        db_path: Optional path to the SQLite database file. Defaults to ``data/northstar.db``.
        reset: If ``True``, clears existing ``skus`` and ``orders`` rows before seeding.

    Returns:
        Path to the initialized SQLite database file.
    """
    target_path = get_db_path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with SEED_FILE_PATH.open("r", encoding="utf-8") as fh:
        seed_payload = json.load(fh)

    now_iso = datetime.now(timezone.utc).isoformat()
    insert_verb = "INSERT OR REPLACE" if reset else "INSERT OR IGNORE"

    conn = sqlite3.connect(str(target_path))
    try:
        conn.executescript(SCHEMA_SQL)
        if reset:
            conn.execute("DELETE FROM orders")
            conn.execute("DELETE FROM skus")

        for sku in seed_payload["skus"]:
            conn.execute(
                f"""
                {insert_verb} INTO skus (
                    sku_id, name, category, store_id, unit_cost, retail_price,
                    on_hand, reorder_point, supplier_name, lead_time_days, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sku["sku_id"],
                    sku["name"],
                    sku["category"],
                    sku["store_id"],
                    float(sku["unit_cost"]),
                    float(sku["retail_price"]),
                    int(sku["on_hand"]),
                    int(sku["reorder_point"]),
                    sku["supplier_name"],
                    int(sku["lead_time_days"]),
                    now_iso,
                ),
            )

        for order in seed_payload["orders"]:
            conn.execute(
                f"""
                {insert_verb} INTO orders (
                    order_id, customer_id, customer_name, customer_email,
                    customer_phone, shipping_address, payment_card_ref,
                    store_id, sku_id, quantity, total_amount, status,
                    order_date, return_window_days, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order["order_id"],
                    order["customer_id"],
                    order["customer_name"],
                    order["customer_email"],
                    order["customer_phone"],
                    order["shipping_address"],
                    order["payment_card_ref"],
                    order["store_id"],
                    order["sku_id"],
                    int(order["quantity"]),
                    float(order["total_amount"]),
                    order["status"],
                    order["order_date"],
                    int(order["return_window_days"]),
                    order["notes"],
                ),
            )

        conn.commit()
    finally:
        conn.close()

    logger.info(
        "Initialized Northstar Retail database at %s (%d SKUs, %d orders).",
        target_path,
        len(seed_payload["skus"]),
        len(seed_payload["orders"]),
    )
    return target_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    seed_database()
