"""
Seed script for Nexus Compute demo.
Creates:
- 1 Company account (`neurocorp` / `password123`) with $250.00 balance
- 1 Provider account (`laptop_b_gamer` / `password123`) with default 00:00–23:59 availability
- 2 Sample Jobs:
  1. Job #1: "Distributed MLP Classifier Training (12 Rounds)" (`gradient_step`, $4.80/hr)
  2. Job #2: "Large Block Matrix Multiplication 160x160 (16 Blocks)" (`matmul_chunk`, $3.60/hr)
Can be run directly via `python -m server.seed` or `--reset` to wipe & recreate.
"""
import argparse
import json
import time

from server.auth import hash_password
from server.db import DB_PATH, get_db, init_db


def ensure_seeded(force_reset: bool = False):
    if force_reset and DB_PATH.exists():
        DB_PATH.unlink()
    init_db()

    with get_db() as conn:
        user_count = conn.execute("SELECT COUNT(*) as c FROM users").fetchone()["c"]
        if user_count > 0 and not force_reset:
            return

        now = time.time()
        pw_hash = hash_password("password123")

        # 1. Create AI Company account
        cur_c = conn.execute(
            "INSERT INTO users (username, password_hash, role, balance, created_at) VALUES (?, ?, 'company', 250.0, ?)",
            ("neurocorp", pw_hash, now),
        )
        company_id = cur_c.lastrowid

        # 2. Create PC Provider account
        cur_p = conn.execute(
            "INSERT INTO users (username, password_hash, role, balance, created_at) VALUES (?, ?, 'provider', 0.0, ?)",
            ("laptop_b_gamer", pw_hash, now),
        )
        provider_id = cur_p.lastrowid

        conn.execute(
            """
            INSERT INTO provider_profiles (
                provider_id, gpu_name, vram_gb, ram_gb, cpu_cores, avail_start, avail_end, isolation_mode, paused, updated_at
            ) VALUES (?, 'Waiting for Agent Auto-Detect...', 0.0, 16.0, 8, '00:00', '23:59', 'pending', 0, ?)
            """,
            (provider_id, now),
        )

        # 3. Create Sample Job 1: Data-Parallel MLP Training (gradient_step)
        train_cfg = {
            "num_rounds": 12,
            "tasks_per_round": 2,
            "batch_size": 64,
            "lr": 0.28,
            "repeats": 5,
        }
        conn.execute(
            """
            INSERT INTO jobs (
                company_id, title, task_type, price_per_hour, hours_needed,
                window_start, window_end, config_json, status, total_tasks, created_at
            ) VALUES (?, ?, 'gradient_step', 4.80, 1.5, '00:00', '23:59', ?, 'open', 24, ?)
            """,
            (
                company_id,
                "Data-Parallel 2-Layer MLP Training (12 Epochs × 2 Batches)",
                json.dumps(train_cfg),
                now,
            ),
        )

        # 4. Create Sample Job 2: Distributed Matrix Multiplication (matmul_chunk)
        matmul_cfg = {
            "matrix_size": 160,
            "grid_size": 4,
            "repeats": 10,
        }
        conn.execute(
            """
            INSERT INTO jobs (
                company_id, title, task_type, price_per_hour, hours_needed,
                window_start, window_end, config_json, status, total_tasks, created_at
            ) VALUES (?, ?, 'matmul_chunk', 3.60, 1.0, '00:00', '23:59', ?, 'open', 16, ?)
            """,
            (
                company_id,
                "Distributed Matrix Multiplication A×B (160×160, 4×4 Block Grid)",
                json.dumps(matmul_cfg),
                now + 1,
            ),
        )

    print("============================================================")
    print(" Nexus Compute Database Seeded Successfully!")
    print("------------------------------------------------------------")
    print(" Company Account : username='neurocorp'      | password='password123'")
    print(" Provider Account: username='laptop_b_gamer' | password='password123'")
    print(" Sample Jobs     :")
    print("   #1 Data-Parallel 2-Layer MLP Training (gradient_step, 24 tasks)")
    print("   #2 Distributed Matrix Multiplication A×B (matmul_chunk, 16 tasks)")
    print("============================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed Nexus Compute SQLite database")
    parser.add_argument("--reset", action="store_true", help="Wipe existing DB and re-seed fresh demo data")
    args = parser.parse_args()
    ensure_seeded(force_reset=args.reset)
