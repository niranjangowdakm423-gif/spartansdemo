"""
SQLite Database Layer for Nexus Compute Coordinator.
Stores users (company/provider), provider availability & hardware specs,
jobs, bookings, tasks, verification logs, and billing ledger entries.
"""
import sqlite3
import json
import time
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "gpushare.db"


@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('company', 'provider')),
                balance REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS provider_profiles (
                provider_id INTEGER PRIMARY KEY,
                gpu_name TEXT NOT NULL DEFAULT 'Unknown GPU/CPU',
                vram_gb REAL NOT NULL DEFAULT 0.0,
                ram_gb REAL NOT NULL DEFAULT 8.0,
                cpu_cores INTEGER NOT NULL DEFAULT 4,
                avail_start TEXT NOT NULL DEFAULT '00:00',
                avail_end TEXT NOT NULL DEFAULT '23:59',
                isolation_mode TEXT NOT NULL DEFAULT 'pending',
                paused INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                FOREIGN KEY(provider_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                task_type TEXT NOT NULL CHECK(task_type IN ('matmul_chunk', 'gradient_step')),
                price_per_hour REAL NOT NULL,
                hours_needed REAL NOT NULL,
                window_start TEXT NOT NULL,
                window_end TEXT NOT NULL,
                config_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'booked', 'running', 'completed', 'failed')),
                total_tasks INTEGER NOT NULL DEFAULT 0,
                completed_tasks INTEGER NOT NULL DEFAULT 0,
                verified_count INTEGER NOT NULL DEFAULT 0,
                cheating_detected INTEGER NOT NULL DEFAULT 0,
                total_compute_sec REAL NOT NULL DEFAULT 0.0,
                total_cost REAL NOT NULL DEFAULT 0.0,
                metrics_json TEXT NOT NULL DEFAULT '[]',
                result_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY(company_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER NOT NULL,
                provider_id INTEGER NOT NULL,
                booked_hours REAL NOT NULL,
                slot_start TEXT NOT NULL,
                slot_end TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'completed', 'cancelled')),
                created_at REAL NOT NULL,
                UNIQUE(job_id, provider_id),
                FOREIGN KEY(job_id) REFERENCES jobs(id),
                FOREIGN KEY(provider_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                job_id INTEGER NOT NULL,
                task_index INTEGER NOT NULL,
                task_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'assigned', 'completed', 'failed')),
                assigned_provider_id INTEGER,
                assigned_worker_id TEXT,
                compute_seconds REAL NOT NULL DEFAULT 0.0,
                verified INTEGER NOT NULL DEFAULT 0,
                verification_note TEXT DEFAULT '',
                retries INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                FOREIGN KEY(job_id) REFERENCES jobs(id)
            );

            CREATE TABLE IF NOT EXISTS ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER NOT NULL,
                task_id TEXT NOT NULL,
                company_id INTEGER NOT NULL,
                provider_id INTEGER NOT NULL,
                compute_seconds REAL NOT NULL,
                price_per_hour REAL NOT NULL,
                amount REAL NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(job_id) REFERENCES jobs(id)
            );
            """
        )


def row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return dict(row)


def rows_to_list(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]
