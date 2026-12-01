"""
NEXUS COMPUTE Coordinator Main Application (FastAPI + SQLite + WebSockets + Task Scheduler).
Runs on Laptop A (binds 0.0.0.0:8000 so Laptop B can connect over Wi-Fi/hotspot).
"""
import asyncio
import datetime
import json
import os
import random
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server.auth import (
    ALLOWED_TASK_TYPES,
    create_jwt,
    decode_jwt,
    decrypt_envelope,
    encrypt_envelope,
    get_current_user,
    hash_password,
    sign_task_payload,
)
from server.db import get_db, init_db, row_to_dict, rows_to_list
from server.workloads import (
    DataParallelTrainingJobState,
    MatMulJobState,
    verify_worker_result,
)

app = FastAPI(title="NEXUS COMPUTE Coordinator & Marketplace API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class AuthRequest(BaseModel):
    username: str
    password: str
    role: Optional[str] = "company"


class ProviderProfileUpdate(BaseModel):
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    ram_gb: Optional[float] = None
    cpu_cores: Optional[int] = None
    avail_start: str = "00:00"
    avail_end: str = "23:59"


class CreateJobRequest(BaseModel):
    title: str
    task_type: str = Field(..., description="'matmul_chunk' or 'gradient_step'")
    price_per_hour: float = Field(default=3.60, gt=0)
    hours_needed: float = Field(default=1.0, gt=0)
    window_start: str = "00:00"
    window_end: str = "23:59"
    require_gpu: bool = False
    config: Dict[str, Any] = Field(default_factory=dict)


class CompanyServerIngestRequest(BaseModel):
    company_username: str = "neurocorp"
    api_key: str = "gpushare-company-live-key-2026"
    title: str = "External Company Server Calculation Dump"
    task_type: str = "matmul_chunk"
    price_per_hour: float = 4.50
    hours_needed: float = 1.0
    callback_url: Optional[str] = None
    matrix_a: Optional[List[List[float]]] = None
    matrix_b: Optional[List[List[float]]] = None
    training_samples: Optional[List[List[float]]] = None
    config: Dict[str, Any] = Field(default_factory=dict)


class ConnectCompanyServerRequest(BaseModel):
    server_url: str
    callback_url: Optional[str] = None
    price_per_hour: float = 4.80
    auto_dispatch_to_provider: bool = True


class BookJobRequest(BaseModel):
    booked_hours: float = 1.0
    slot_start: str = "00:00"
    slot_end: str = "23:59"


class KillSwitchRequest(BaseModel):
    paused: bool


# ---------------------------------------------------------------------------
# In-Memory Runtime State for Connected Workers, Active Jobs & Live Logs
# ---------------------------------------------------------------------------
class ConnectedWorker:
    def __init__(
        self,
        worker_id: str,
        provider_id: int,
        provider_username: str,
        websocket: WebSocket,
    ):
        self.worker_id = worker_id
        self.provider_id = provider_id
        self.provider_username = provider_username
        self.websocket = websocket
        self.busy: bool = False
        self.current_task_id: Optional[str] = None
        self.current_job_id: Optional[int] = None
        self.task_started_at: float = 0.0
        self.paused: bool = False
        self.cheat_mode: bool = False  # For live demo of anti-cheat verification!
        self.specs: Dict[str, Any] = {
            "has_gpu": False,
            "gpu_name": "Detecting...",
            "device": "cpu",
            "vram_gb": 0.0,
            "ram_gb": 8.0,
            "cpu_cores": 4,
        }
        self.telemetry: Dict[str, Any] = {
            "gpu_util_pct": 0.0,
            "gpu_temp_c": 42.0,
            "ram_used_gb": 0.0,
            "ram_total_gb": 8.0,
            "ram_pct": 0.0,
            "cpu_pct": 0.0,
            "updated_at": time.time(),
        }
        self.privacy_proof: Dict[str, Any] = {
            "isolation_mode": "detecting",
            "isolation_warning": None,
            "container_mounts": [],
            "readonly_rootfs": True,
            "network_policy": "Outbound WebSocket to Coordinator ONLY",
            "whitelisted_tasks": sorted(list(ALLOWED_TASK_TYPES)),
            "arbitrary_code_execution": "BLOCKED (Cryptographic HMAC-SHA256 + Whitelist)",
            "encryption": "Fernet AES-128-CBC + HMAC-SHA256 Authenticated Envelopes",
        }
        self.connected_at: float = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "provider_id": self.provider_id,
            "provider_username": self.provider_username,
            "busy": self.busy,
            "current_task_id": self.current_task_id,
            "current_job_id": self.current_job_id,
            "paused": self.paused,
            "cheat_mode": self.cheat_mode,
            "specs": self.specs,
            "telemetry": self.telemetry,
            "privacy_proof": self.privacy_proof,
            "connected_at": self.connected_at,
        }


# Active worker connections keyed by worker_id
connected_workers: Dict[str, ConnectedWorker] = {}

# Active workload engines keyed by job_id
active_workloads: Dict[int, Union[MatMulJobState, DataParallelTrainingJobState]] = {}

# Live event log per provider_id and global for UI streaming
provider_logs: Dict[int, List[Dict[str, Any]]] = {}
global_events: List[Dict[str, Any]] = []

# External Company Server Integration State (tracks calculation dumps & returned webhook outputs)
company_server_dumps: List[Dict[str, Any]] = []
COMPANY_API_KEY = os.environ.get("GPUSHARE_COMPANY_API_KEY", os.environ.get("COMPANY_API_KEY", "gpushare-company-live-key-2026"))
CONFIGURED_COMPANY_SERVER_URL = os.environ.get("COMPANY_SERVER_URL", "").rstrip("/")


def add_event_log(
    level: str,
    message: str,
    provider_id: Optional[int] = None,
    job_id: Optional[int] = None,
    task_id: Optional[str] = None,
):
    entry = {
        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
        "ts_epoch": time.time(),
        "level": level,
        "message": message,
        "provider_id": provider_id,
        "job_id": job_id,
        "task_id": task_id,
    }
    global_events.insert(0, entry)
    if len(global_events) > 150:
        global_events.pop()
    if provider_id is not None:
        lst = provider_logs.setdefault(provider_id, [])
        lst.insert(0, entry)
        if len(lst) > 120:
            lst.pop()


def is_within_time_window(start_hhmm: str, end_hhmm: str, now_hhmm: Optional[str] = None) -> bool:
    """
    Checks whether current local HH:MM is inside the booked [start_hhmm, end_hhmm] window.
    Supports overnight windows (e.g. 22:00 -> 06:00) as well as standard windows (00:00 -> 23:59).
    """
    if not start_hhmm or not end_hhmm:
        return True
    if now_hhmm is None:
        now_hhmm = datetime.datetime.now().strftime("%H:%M")
    try:
        if start_hhmm <= end_hhmm:
            return start_hhmm <= now_hhmm <= end_hhmm
        else:
            # Overnight range
            return now_hhmm >= start_hhmm or now_hhmm <= end_hhmm
    except Exception:
        return True


def initialize_workload_for_job(job_row: Dict[str, Any]) -> Union[MatMulJobState, DataParallelTrainingJobState]:
    job_id = job_row["id"]
    if job_id in active_workloads:
        return active_workloads[job_id]

    cfg = json.loads(job_row.get("config_json") or "{}")
    task_type = job_row["task_type"]

    if task_type == "matmul_chunk":
        matrix_size = int(cfg.get("matrix_size", 160))
        grid_size = int(cfg.get("grid_size", 4))
        repeats = int(cfg.get("repeats", 10))
        custom_a = cfg.get("custom_a")
        custom_b = cfg.get("custom_b")
        formula = str(cfg.get("formula", "random_normal"))
        state = MatMulJobState(
            job_id=job_id,
            matrix_size=matrix_size,
            grid_size=grid_size,
            repeats=repeats,
            custom_a=custom_a,
            custom_b=custom_b,
            formula=formula,
        )
    elif task_type == "gradient_step":
        num_rounds = int(cfg.get("num_rounds", 12))
        tasks_per_round = int(cfg.get("tasks_per_round", 2))
        batch_size = int(cfg.get("batch_size", 64))
        lr = float(cfg.get("lr", 0.28))
        repeats = int(cfg.get("repeats", 5))
        custom_samples = cfg.get("custom_samples")
        state = DataParallelTrainingJobState(
            job_id=job_id,
            num_rounds=num_rounds,
            tasks_per_round=tasks_per_round,
            batch_size=batch_size,
            lr=lr,
            repeats=repeats,
            custom_samples=custom_samples,
        )
    else:
        raise ValueError(f"Unsupported task_type {task_type}")

    active_workloads[job_id] = state

    # Ensure tasks exist in SQLite DB
    with get_db() as conn:
        existing = conn.execute("SELECT COUNT(*) as c FROM tasks WHERE job_id = ?", (job_id,)).fetchone()["c"]
        if existing == 0:
            now = time.time()
            for t in state.tasks:
                conn.execute(
                    """
                    INSERT INTO tasks (id, job_id, task_index, task_type, status, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', ?)
                    """,
                    (t["task_id"], job_id, t["task_index"], t["task_type"], now),
                )
            conn.execute(
                "UPDATE jobs SET total_tasks = ? WHERE id = ?",
                (len(state.tasks), job_id),
            )
        else:
            # Sync status from DB if server restarted
            db_tasks = conn.execute("SELECT id, task_index, status FROM tasks WHERE job_id = ?", (job_id,)).fetchall()
            for dbt in db_tasks:
                idx = dbt["task_index"]
                if 0 <= idx < len(state.tasks):
                    # Reset stuck 'assigned' tasks back to 'pending'
                    st = "pending" if dbt["status"] == "assigned" else dbt["status"]
                    state.tasks[idx]["status"] = st
            conn.execute("UPDATE tasks SET status = 'pending' WHERE job_id = ? AND status = 'assigned'", (job_id,))

    return state


# ---------------------------------------------------------------------------
# Background Task Scheduler Loop
# ---------------------------------------------------------------------------
scheduler_task: Optional[asyncio.Task] = None


async def scheduler_loop():
    """
    Continuously matches pending tasks from booked/running jobs to connected, unpaused,
    idle workers whose provider has an active booking for that job AND is currently inside
    both the job's time window and the provider's booked time slot.
    Also recovers timed-out tasks (> 20s) and retries them on available workers.
    """
    while True:
        try:
            await dispatch_tick()
        except Exception as exc:
            print(f"[Scheduler Error] {exc}")
        await asyncio.sleep(0.25)


async def dispatch_tick():
    now = time.time()
    now_hhmm = datetime.datetime.now().strftime("%H:%M")

    # 1. Check for timed-out in-flight tasks (> 25 seconds)
    for wid, worker in list(connected_workers.items()):
        if worker.busy and worker.current_task_id and (now - worker.task_started_at > 25.0):
            tid = worker.current_task_id
            jid = worker.current_job_id
            add_event_log(
                "WARN",
                f"Task {tid} timed out on worker {wid}. Re-queueing for retry.",
                provider_id=worker.provider_id,
                job_id=jid,
                task_id=tid,
            )
            _reset_task_to_pending(jid, tid, increment_retry=True)
            worker.busy = False
            worker.current_task_id = None
            worker.current_job_id = None

    # 2. Find idle, unpaused workers
    idle_workers = [w for w in connected_workers.values() if not w.busy and not w.paused]
    if not idle_workers:
        return

    # Shuffle or sort idle workers for fair round-robin distribution across multiple workers
    random.shuffle(idle_workers)

    with get_db() as conn:
        active_jobs = rows_to_list(
            conn.execute(
                "SELECT * FROM jobs WHERE status IN ('booked', 'running') ORDER BY id ASC"
            ).fetchall()
        )
        if not active_jobs:
            return

        bookings_rows = rows_to_list(
            conn.execute("SELECT * FROM bookings WHERE status = 'active'").fetchall()
        )
        profiles_rows = rows_to_list(
            conn.execute("SELECT * FROM provider_profiles").fetchall()
        )

    profiles_by_pid = {p["provider_id"]: p for p in profiles_rows}
    bookings_by_job: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for b in bookings_rows:
        bookings_by_job.setdefault(b["job_id"], {})[b["provider_id"]] = b

    for job in active_jobs:
        job_id = job["id"]
        # Enforce Job Time Window
        if not is_within_time_window(job["window_start"], job["window_end"], now_hhmm):
            continue

        job_bookings = bookings_by_job.get(job_id, {})
        if not job_bookings:
            continue

        state = initialize_workload_for_job(job)

        # Determine which task indices are ready to be dispatched right now
        if isinstance(state, DataParallelTrainingJobState):
            ready_indices = state.get_dispatchable_task_indices()
        else:
            ready_indices = [t["task_index"] for t in state.tasks if t["status"] == "pending"]

        if not ready_indices:
            continue

        for task_idx in ready_indices:
            task_obj = state.tasks[task_idx]
            if task_obj["status"] != "pending":
                continue

            # Find an eligible idle worker whose provider booked this job, is inside their booked time slot, AND has a dedicated GPU!
            chosen_worker: Optional[ConnectedWorker] = None
            for w in idle_workers:
                if w.busy or w.paused:
                    continue
                # STRICT GPU ENFORCEMENT: Never dispatch tasks to a laptop without a dedicated GPU (>= 1 GB VRAM)!
                if not (
                    w.specs.get("has_gpu")
                    and w.specs.get("device") == "cuda"
                    and float(w.specs.get("vram_gb", 0.0)) >= 1.0
                ):
                    continue
                pid = w.provider_id
                if pid not in job_bookings:
                    continue
                booking = job_bookings[pid]
                profile = profiles_by_pid.get(pid)
                if profile and profile.get("paused"):
                    continue
                # Enforce booked time slot window!
                if not is_within_time_window(booking["slot_start"], booking["slot_end"], now_hhmm):
                    continue
                if profile and not is_within_time_window(profile["avail_start"], profile["avail_end"], now_hhmm):
                    continue
                chosen_worker = w
                break

            if chosen_worker is None:
                break  # No eligible idle worker for this job right now

            # Dispatch task to chosen_worker over encrypted WebSocket envelope!
            await _dispatch_task_to_worker(job, state, task_obj, chosen_worker)


async def _dispatch_task_to_worker(
    job: Dict[str, Any],
    state: Union[MatMulJobState, DataParallelTrainingJobState],
    task_obj: Dict[str, Any],
    worker: ConnectedWorker,
):
    job_id = job["id"]
    task_id = task_obj["task_id"]
    task_type = task_obj["task_type"]
    payload = task_obj["payload"]

    # Sign the task payload with HMAC-SHA256
    signature = sign_task_payload(task_id, task_type, payload)

    envelope_inner = {
        "type": "execute_task",
        "job_id": job_id,
        "task_id": task_id,
        "task_index": task_obj["task_index"],
        "task_type": task_type,
        "payload": payload,
        "signature": signature,
        "simulate_cheat": worker.cheat_mode,
        "dispatched_at": time.time(),
    }
    encrypted_token = encrypt_envelope(envelope_inner)

    try:
        task_obj["status"] = "assigned"
        worker.busy = True
        worker.current_task_id = task_id
        worker.current_job_id = job_id
        worker.task_started_at = time.time()

        with get_db() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'assigned', assigned_provider_id = ?, assigned_worker_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (worker.provider_id, worker.worker_id, time.time(), task_id),
            )
            if job["status"] == "booked":
                conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))

        await worker.websocket.send_json({"encrypted": encrypted_token})
        add_event_log(
            "INFO",
            f"Dispatched signed task {task_id} ({task_type}) to worker {worker.worker_id}",
            provider_id=worker.provider_id,
            job_id=job_id,
            task_id=task_id,
        )
    except Exception as exc:
        task_obj["status"] = "pending"
        worker.busy = False
        worker.current_task_id = None
        worker.current_job_id = None
        _reset_task_to_pending(job_id, task_id, increment_retry=True)
        add_event_log(
            "ERROR",
            f"Failed to send task {task_id} to {worker.worker_id}: {exc}",
            provider_id=worker.provider_id,
            job_id=job_id,
            task_id=task_id,
        )


def _reset_task_to_pending(job_id: Optional[int], task_id: Optional[str], increment_retry: bool = False):
    if job_id is None or task_id is None:
        return
    state = active_workloads.get(job_id)
    if state:
        for t in state.tasks:
            if t["task_id"] == task_id:
                t["status"] = "pending"
                break
    with get_db() as conn:
        if increment_retry:
            conn.execute(
                "UPDATE tasks SET status = 'pending', retries = retries + 1, updated_at = ? WHERE id = ?",
                (time.time(), task_id),
            )
        else:
            conn.execute(
                "UPDATE tasks SET status = 'pending', updated_at = ? WHERE id = ?",
                (time.time(), task_id),
            )


async def handle_worker_task_result(worker: ConnectedWorker, msg: Dict[str, Any]):
    """
    Processes a task result returned by a worker:
    1. Releases worker busy state
    2. Performs anti-cheat verification on ~35% of tasks (or 100% if cheat mode was triggered)
    3. If cheating is caught: rejects result, logs security alert, turns off one-shot cheat flag, re-queues task!
    4. If valid: applies result to workload engine, bills company & credits provider in the ledger,
       and marks job completed if all tasks are done.
    """
    job_id = int(msg["job_id"])
    task_id = str(msg["task_id"])
    task_index = int(msg["task_index"])
    compute_sec = max(0.05, float(msg.get("compute_seconds", 0.25)))
    result_data = msg.get("result", {})
    error_msg = msg.get("error")

    worker.busy = False
    worker.current_task_id = None
    worker.current_job_id = None

    if error_msg:
        add_event_log(
            "ERROR",
            f"Worker {worker.worker_id} reported error on {task_id}: {error_msg}. Retrying.",
            provider_id=worker.provider_id,
            job_id=job_id,
            task_id=task_id,
        )
        _reset_task_to_pending(job_id, task_id, increment_retry=True)
        return

    with get_db() as conn:
        job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
    if not job:
        return

    state = initialize_workload_for_job(job)
    if task_index < 0 or task_index >= len(state.tasks):
        return
    task_obj = state.tasks[task_index]

    # Ignore duplicate completions
    if task_obj["status"] == "completed":
        return

    # Anti-Cheat Verification: verify every 3rd task, plus always verify if cheat_mode or simulated_cheat flag present
    should_verify = (task_index % 3 == 0) or bool(msg.get("cheated")) or worker.cheat_mode
    verified_flag = 0
    verification_note = "Accepted"

    if should_verify:
        is_valid, max_diff, v_note = verify_worker_result(
            task_obj["task_type"], task_obj["payload"], result_data
        )
        verification_note = v_note
        if not is_valid:
            # Caught cheating! Reset one-shot cheat mode so retry succeeds cleanly, log alert, and do NOT pay!
            worker.cheat_mode = False
            with get_db() as conn:
                conn.execute(
                    "UPDATE jobs SET cheating_detected = cheating_detected + 1 WHERE id = ?",
                    (job_id,),
                )
            add_event_log(
                "SECURITY",
                f"ANTI-CHEAT ALERT on {task_id} from {worker.worker_id}: {v_note}! Result rejected, payment Slashed ($0.00), re-queueing task.",
                provider_id=worker.provider_id,
                job_id=job_id,
                task_id=task_id,
            )
            _reset_task_to_pending(job_id, task_id, increment_retry=True)
            return
        else:
            verified_flag = 1
            add_event_log(
                "VERIFY",
                f"Spot-check verification PASSED for {task_id} ({v_note})",
                provider_id=worker.provider_id,
                job_id=job_id,
                task_id=task_id,
            )

    # Apply result to workload state
    task_obj["status"] = "completed"
    if isinstance(state, MatMulJobState):
        state.apply_task_result(task_index, result_data)
    elif isinstance(state, DataParallelTrainingJobState):
        round_done = state.apply_task_result(task_index, result_data)
        if round_done:
            latest = state.metrics_history[-1]
            add_event_log(
                "TRAIN",
                f"Job #{job_id} Round {latest['round']}/{state.num_rounds} complete — Loss: {latest['loss']:.4f}, Accuracy: {latest['accuracy']:.1f}%",
                provider_id=worker.provider_id,
                job_id=job_id,
                task_id=task_id,
            )

    # Billing calculation:
    # We bill actual compute-seconds at the job's price_per_hour, with a demo multiplier (e.g. 60x) so sub-second tasks show visible cents/dollars in the live ledger, while recording exact compute_seconds!
    price_per_hour = float(job["price_per_hour"])
    # Standard rate: (compute_sec / 3600) * price_per_hour. To make live demo balances readable without waiting hours,
    # we also show high-precision USD and apply a 30x demo time-acceleration factor on ledger payout.
    BILLING_ACCELERATION = 30.0
    amount = round((compute_sec / 3600.0) * price_per_hour * BILLING_ACCELERATION, 6)

    now = time.time()
    completed_count = sum(1 for t in state.tasks if t["status"] == "completed")
    all_done = completed_count >= len(state.tasks)

    metrics_json = (
        json.dumps(state.metrics_history)
        if isinstance(state, DataParallelTrainingJobState)
        else job["metrics_json"]
    )
    result_json = json.dumps(state.finalize_summary()) if all_done else job["result_json"]
    new_job_status = "completed" if all_done else "running"

    with get_db() as conn:
        conn.execute(
            """
            UPDATE tasks
            SET status = 'completed', compute_seconds = ?, verified = ?, verification_note = ?, updated_at = ?
            WHERE id = ?
            """,
            (compute_sec, verified_flag, verification_note, now, task_id),
        )
        conn.execute(
            """
            UPDATE jobs
            SET status = ?,
                completed_tasks = ?,
                verified_count = verified_count + ?,
                total_compute_sec = total_compute_sec + ?,
                total_cost = total_cost + ?,
                metrics_json = ?,
                result_json = ?
            WHERE id = ?
            """,
            (
                new_job_status,
                completed_count,
                verified_flag,
                compute_sec,
                amount,
                metrics_json,
                result_json,
                job_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO ledger (job_id, task_id, company_id, provider_id, compute_seconds, price_per_hour, amount, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                task_id,
                job["company_id"],
                worker.provider_id,
                compute_sec,
                price_per_hour,
                amount,
                now,
            ),
        )
        # Debit company, credit provider
        conn.execute("UPDATE users SET balance = balance - ? WHERE id = ?", (amount, job["company_id"]))
        conn.execute("UPDATE users SET balance = balance + ? WHERE id = ?", (amount, worker.provider_id))

        if all_done:
            conn.execute("UPDATE bookings SET status = 'completed' WHERE job_id = ?", (job_id,))

    add_event_log(
        "BILLING",
        f"Completed {task_id} in {compute_sec:.2f}s (+${amount:.4f} credited to {worker.provider_username})",
        provider_id=worker.provider_id,
        job_id=job_id,
        task_id=task_id,
    )

    if all_done:
        final_summary = state.finalize_summary()
        add_event_log(
            "SUCCESS",
            f"Job #{job_id} ({job['title']}) finished all {len(state.tasks)} tasks on Customer PC! Final output verified & ready.",
            provider_id=worker.provider_id,
            job_id=job_id,
        )
        # If this job originated from an external Company Server dump or has a callback_url, push the Customer PC's computed output back automatically!
        cfg = json.loads(job.get("config_json") or "{}")
        cb_url = cfg.get("callback_url")
        for dump_entry in company_server_dumps:
            if dump_entry.get("job_id") == job_id:
                dump_entry["status"] = "output_returned_to_company_server"
                dump_entry["completed_at"] = datetime.datetime.now().strftime("%H:%M:%S")
                dump_entry["computed_by_pc"] = worker.worker_id
                dump_entry["provider_username"] = worker.provider_username
                dump_entry["output_summary"] = final_summary

        if cb_url:
            asyncio.create_task(_push_output_to_company_server(job_id, job["title"], cb_url, final_summary, worker.worker_id))


async def _push_output_to_company_server(
    job_id: int,
    title: str,
    callback_url: str,
    output_summary: Dict[str, Any],
    worker_id: str,
    max_retries: int = 3,
):
    payload = {
        "event": "calculation_completed",
        "job_id": job_id,
        "title": title,
        "executed_by_customer_pc": worker_id,
        "verified": True,
        "output": output_summary,
        "timestamp": time.time(),
    }
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": COMPANY_API_KEY,
    }
    backoff_delays = [1.0, 2.0, 4.0]
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(callback_url, json=payload, headers=headers)
            if 200 <= resp.status_code < 300:
                for d in company_server_dumps:
                    if d.get("job_id") == job_id:
                        d["webhook_delivered"] = True
                        d["webhook_attempts"] = attempt
                        d["webhook_received_at"] = datetime.datetime.now().strftime("%H:%M:%S")
                add_event_log(
                    "SUCCESS",
                    f"Webhook delivered Job #{job_id} output to Company Server ({callback_url} -> HTTP {resp.status_code} on attempt {attempt}/{max_retries})",
                    job_id=job_id,
                )
                return
            last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
        except Exception as exc:
            last_err = str(exc)

        if attempt < max_retries:
            delay = backoff_delays[min(attempt - 1, len(backoff_delays) - 1)]
            add_event_log(
                "WARN",
                f"Webhook attempt {attempt}/{max_retries} to {callback_url} failed ({last_err}). Retrying in {delay:.0f}s...",
                job_id=job_id,
            )
            await asyncio.sleep(delay)

    add_event_log(
        "WARN",
        f"Webhook delivery to {callback_url} exhausted {max_retries} retries ({last_err}). Company Server can still retrieve via GET /jobs/{job_id}/result.",
        job_id=job_id,
    )


# ---------------------------------------------------------------------------
# FastAPI Lifespan / Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def on_startup():
    global scheduler_task
    init_db()
    # Auto-seed demo accounts & sample jobs if database is empty
    from server.seed import ensure_seeded
    ensure_seeded()
    scheduler_task = asyncio.create_task(scheduler_loop())
    lan_ip = get_lan_ip()
    port = get_server_port()
    print(f"[NEXUS COMPUTE Coordinator] Bound to 0.0.0.0:{port} | LAN IP: http://{lan_ip}:{port}")
    if CONFIGURED_COMPANY_SERVER_URL:
        print(f"[NEXUS COMPUTE Coordinator] Configured External Company Server: {CONFIGURED_COMPANY_SERVER_URL}")


@app.on_event("shutdown")
async def on_shutdown():
    global scheduler_task
    if scheduler_task:
        scheduler_task.cancel()


# ---------------------------------------------------------------------------
# Helper: Get Local LAN IP for Two-Laptop Demo
# ---------------------------------------------------------------------------
def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# ---------------------------------------------------------------------------
# REST Endpoints: Auth & Info
# ---------------------------------------------------------------------------
def get_server_port() -> int:
    return int(os.environ.get("GPUSHARE_PORT", "8080"))


@app.get("/api/info")
def api_info():
    lan_ip = get_lan_ip()
    port = get_server_port()
    return {
        "platform": "NEXUS COMPUTE Distributed Compute Marketplace",
        "lan_ip": lan_ip,
        "port": port,
        "coordinator_http": f"http://{lan_ip}:{port}",
        "coordinator_ws": f"ws://{lan_ip}:{port}/ws/worker",
        "company_server_url": CONFIGURED_COMPANY_SERVER_URL,
        "whitelisted_tasks": sorted(list(ALLOWED_TASK_TYPES)),
        "connected_workers_count": len(connected_workers),
        "server_time_hhmm": datetime.datetime.now().strftime("%H:%M"),
    }


@app.post("/api/auth/register")
def register_user(req: AuthRequest):
    if req.role not in ("company", "provider"):
        raise HTTPException(status_code=400, detail="Role must be 'company' or 'provider'")
    username = req.username.strip()
    if not username or len(username) < 2:
        raise HTTPException(status_code=400, detail="Username too short")
    pw_hash = hash_password(req.password)
    initial_balance = 100.0 if req.role == "company" else 0.0
    now = time.time()

    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="Username already exists")
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, role, balance, created_at) VALUES (?, ?, ?, ?, ?)",
            (username, pw_hash, req.role, initial_balance, now),
        )
        user_id = cur.lastrowid
        if req.role == "provider":
            conn.execute(
                """
                INSERT INTO provider_profiles (provider_id, gpu_name, vram_gb, ram_gb, cpu_cores, avail_start, avail_end, updated_at)
                VALUES (?, 'Auto-Detect Pending', 0.0, 8.0, 4, '00:00', '23:59', ?)
                """,
                (user_id, now),
            )

    token = create_jwt(user_id, username, req.role)
    return {
        "token": token,
        "user": {
            "id": user_id,
            "username": username,
            "role": req.role,
            "balance": initial_balance,
        },
    }


@app.post("/api/auth/login")
def login_user(req: AuthRequest):
    username = req.username.strip()
    pw_hash = hash_password(req.password)
    with get_db() as conn:
        user = row_to_dict(
            conn.execute(
                "SELECT id, username, role, balance FROM users WHERE username = ? AND password_hash = ?",
                (username, pw_hash),
            ).fetchone()
        )
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_jwt(user["id"], user["username"], user["role"])
    return {"token": token, "user": user}


@app.get("/api/auth/me")
def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    uid = current_user["user_id"]
    with get_db() as conn:
        user = row_to_dict(
            conn.execute("SELECT id, username, role, balance, created_at FROM users WHERE id = ?", (uid,)).fetchone()
        )
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        profile = None
        if user["role"] == "provider":
            profile = row_to_dict(
                conn.execute("SELECT * FROM provider_profiles WHERE provider_id = ?", (uid,)).fetchone()
            )
    return {"user": user, "profile": profile}


@app.get("/api/demo/accounts")
def get_demo_accounts():
    """Returns quick-switch demo credentials so the presenter can log in with 1 click on Laptop A or B."""
    with get_db() as conn:
        users = rows_to_list(
            conn.execute("SELECT id, username, role, balance FROM users ORDER BY id ASC").fetchall()
        )
    return {
        "accounts": users,
        "default_password": "password123",
    }


# ---------------------------------------------------------------------------
# REST Endpoints: Jobs (Company & Provider Marketplace)
# ---------------------------------------------------------------------------
@app.get("/api/jobs")
def list_jobs():
    with get_db() as conn:
        jobs = rows_to_list(
            conn.execute(
                """
                SELECT j.*, u.username as company_name
                FROM jobs j
                JOIN users u ON u.id = j.company_id
                ORDER BY j.id DESC
                """
            ).fetchall()
        )
        bookings = rows_to_list(
            conn.execute(
                """
                SELECT b.*, u.username as provider_name
                FROM bookings b
                JOIN users u ON u.id = b.provider_id
                ORDER BY b.id ASC
                """
            ).fetchall()
        )

    bookings_by_job: Dict[int, List[Dict[str, Any]]] = {}
    for b in bookings:
        bookings_by_job.setdefault(b["job_id"], []).append(b)

    for j in jobs:
        j["config"] = json.loads(j.get("config_json") or "{}")
        j["metrics"] = json.loads(j.get("metrics_json") or "[]")
        j["result"] = json.loads(j["result_json"]) if j.get("result_json") else None
        j["bookings"] = bookings_by_job.get(j["id"], [])

    return {"jobs": jobs}


@app.post("/api/jobs")
def create_job(req: CreateJobRequest, current_user: Dict[str, Any] = Depends(get_current_user)):
    if current_user["role"] != "company":
        raise HTTPException(status_code=403, detail="Only company accounts can post jobs")
    if req.task_type not in ALLOWED_TASK_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Task type '{req.task_type}' rejected. Only signed whitelisted types allowed: {sorted(list(ALLOWED_TASK_TYPES))}",
        )

    now = time.time()
    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO jobs (
                company_id, title, task_type, price_per_hour, hours_needed,
                window_start, window_end, config_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                current_user["user_id"],
                req.title.strip(),
                req.task_type,
                req.price_per_hour,
                req.hours_needed,
                req.window_start,
                req.window_end,
                json.dumps(req.config),
                now,
            ),
        )
        job_id = cur.lastrowid
        job_row = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    # Pre-initialize tasks so total_tasks is immediately visible in the marketplace
    state = initialize_workload_for_job(job_row)
    add_event_log(
        "INFO",
        f"Company '{current_user['username']}' posted Job #{job_id}: {req.title} ({req.task_type}, {len(state.tasks)} tasks @ ${req.price_per_hour:.2f}/hr)",
        job_id=job_id,
    )
    with get_db() as conn:
        updated = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
    return {"job": updated}


@app.get("/api/jobs/{job_id}")
def get_job_detail(job_id: int):
    with get_db() as conn:
        job = row_to_dict(
            conn.execute(
                """
                SELECT j.*, u.username as company_name
                FROM jobs j
                JOIN users u ON u.id = j.company_id
                WHERE j.id = ?
                """,
                (job_id,),
            ).fetchone()
        )
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        tasks = rows_to_list(
            conn.execute(
                "SELECT * FROM tasks WHERE job_id = ? ORDER BY task_index ASC",
                (job_id,),
            ).fetchall()
        )
        bookings = rows_to_list(
            conn.execute(
                """
                SELECT b.*, u.username as provider_name
                FROM bookings b
                JOIN users u ON u.id = b.provider_id
                WHERE b.job_id = ?
                """,
                (job_id,),
            ).fetchall()
        )
    job["config"] = json.loads(job.get("config_json") or "{}")
    job["metrics"] = json.loads(job.get("metrics_json") or "[]")
    job["result"] = json.loads(job["result_json"]) if job.get("result_json") else None
    job["tasks"] = tasks
    job["bookings"] = bookings
    return {"job": job}


@app.get("/api/jobs/{job_id}/download")
def download_job_result(job_id: int):
    with get_db() as conn:
        job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        ledger_entries = rows_to_list(
            conn.execute("SELECT * FROM ledger WHERE job_id = ? ORDER BY id ASC", (job_id,)).fetchall()
        )
    result_payload = {
        "job_id": job["id"],
        "title": job["title"],
        "task_type": job["task_type"],
        "status": job["status"],
        "total_tasks": job["total_tasks"],
        "completed_tasks": job["completed_tasks"],
        "verified_tasks_spot_checked": job["verified_count"],
        "cheating_attempts_caught": job["cheating_detected"],
        "total_compute_seconds": round(job["total_compute_sec"], 4),
        "total_cost_usd": round(job["total_cost"], 6),
        "metrics_curve": json.loads(job.get("metrics_json") or "[]"),
        "final_output": json.loads(job["result_json"]) if job.get("result_json") else None,
        "billing_ledger": ledger_entries,
    }
    return JSONResponse(
        content=result_payload,
        headers={"Content-Disposition": f'attachment; filename="nexus_compute_job_{job_id}_result.json"'},
    )


@app.post("/api/jobs/{job_id}/book")
def book_job(
    job_id: int,
    req: BookJobRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if current_user["role"] != "provider":
        raise HTTPException(status_code=403, detail="Only provider accounts can accept and book jobs")

    provider_id = current_user["user_id"]
    now = time.time()

    # Enforce that the provider has at least one connected worker with a dedicated GPU before allowing booking!
    provider_workers = [w for w in connected_workers.values() if w.provider_id == provider_id]
    if not provider_workers:
        raise HTTPException(
            status_code=400,
            detail="Connect your Worker Agent first so NEXUS COMPUTE can verify your dedicated GPU hardware before booking a job.",
        )
    gpu_workers = [w for w in provider_workers if w.specs.get("has_gpu")]
    if not gpu_workers:
        raise HTTPException(
            status_code=400,
            detail="HARDWARE REJECTED: Your laptop does NOT have a dedicated GPU! NEXUS COMPUTE strictly requires a dedicated GPU to accept or run jobs.",
        )

    with get_db() as conn:
        job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] == "completed":
            raise HTTPException(status_code=400, detail="Job is already completed")

        # Check if this provider already has ANOTHER active booking for a currently incomplete job
        other_active = conn.execute(
            """
            SELECT b.job_id, j.title
            FROM bookings b
            JOIN jobs j ON j.id = b.job_id
            WHERE b.provider_id = ? AND b.status = 'active' AND j.status IN ('booked', 'running') AND b.job_id != ?
            """,
            (provider_id, job_id),
        ).fetchone()
        if other_active:
            raise HTTPException(
                status_code=400,
                detail=f"Your PC is already actively booked on Job #{other_active['job_id']} ({other_active['title']}). Wait for it to finish (or cancel it) before booking another job.",
            )

        # Upsert booking so a provider can also update their booked time slot
        existing = conn.execute(
            "SELECT id FROM bookings WHERE job_id = ? AND provider_id = ?",
            (job_id, provider_id),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE bookings
                SET booked_hours = ?, slot_start = ?, slot_end = ?, status = 'active'
                WHERE id = ?
                """,
                (req.booked_hours, req.slot_start, req.slot_end, existing["id"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO bookings (job_id, provider_id, booked_hours, slot_start, slot_end, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'active', ?)
                """,
                (job_id, provider_id, req.booked_hours, req.slot_start, req.slot_end, now),
            )

        if job["status"] == "open":
            conn.execute("UPDATE jobs SET status = 'booked' WHERE id = ?", (job_id,))

        updated_job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    initialize_workload_for_job(updated_job)

    in_window = is_within_time_window(req.slot_start, req.slot_end) and is_within_time_window(
        updated_job["window_start"], updated_job["window_end"]
    )
    window_note = (
        "Inside booked window — dispatching tasks immediately!"
        if in_window
        else f"Outside booked window ({req.slot_start}–{req.slot_end}) — scheduler will hold tasks until window opens."
    )
    add_event_log(
        "BOOKING",
        f"Provider '{current_user['username']}' accepted Job #{job_id} ({updated_job['title']}) for slot {req.slot_start}–{req.slot_end} ({req.booked_hours}h). {window_note}",
        provider_id=provider_id,
        job_id=job_id,
    )
    return {
        "status": "booked",
        "job_id": job_id,
        "slot_start": req.slot_start,
        "slot_end": req.slot_end,
        "in_active_window": in_window,
        "message": window_note,
    }


@app.post("/api/jobs/{job_id}/unbook")
def unbook_job(
    job_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if current_user["role"] != "provider":
        raise HTTPException(status_code=403, detail="Only provider accounts can unbook jobs")
    provider_id = current_user["user_id"]
    with get_db() as conn:
        conn.execute(
            "DELETE FROM bookings WHERE job_id = ? AND provider_id = ?",
            (job_id, provider_id),
        )
        rem = conn.execute(
            "SELECT COUNT(*) as c FROM bookings WHERE job_id = ? AND status = 'active'",
            (job_id,),
        ).fetchone()["c"]
        if rem == 0:
            conn.execute("UPDATE jobs SET status = 'open' WHERE id = ? AND status != 'completed'", (job_id,))
    add_event_log(
        "INFO",
        f"Provider '{current_user['username']}' released booking on Job #{job_id}. PC is now free to book another job.",
        provider_id=provider_id,
        job_id=job_id,
    )
    return {"status": "unbooked", "job_id": job_id}


@app.post("/api/jobs/{job_id}/reset")
def reset_job(job_id: int):
    """Resets a job back to open/booked so the presenter can re-run it with 1 vs N workers to compare speedups."""
    with get_db() as conn:
        job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        has_bookings = conn.execute(
            "SELECT COUNT(*) as c FROM bookings WHERE job_id = ?", (job_id,)
        ).fetchone()["c"]
        new_status = "booked" if has_bookings > 0 else "open"
        conn.execute("DELETE FROM tasks WHERE job_id = ?", (job_id,))
        conn.execute(
            """
            UPDATE jobs
            SET status = ?, completed_tasks = 0, verified_count = 0, cheating_detected = 0,
                total_compute_sec = 0.0, total_cost = 0.0, metrics_json = '[]', result_json = NULL
            WHERE id = ?
            """,
            (new_status, job_id),
        )
        conn.execute("UPDATE bookings SET status = 'active' WHERE job_id = ?", (job_id,))
        job_row = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    if job_id in active_workloads:
        del active_workloads[job_id]
    initialize_workload_for_job(job_row)
    add_event_log("INFO", f"Job #{job_id} ({job['title']}) reset and ready for fresh execution.", job_id=job_id)
    return {"status": "reset", "job_id": job_id}


# ---------------------------------------------------------------------------
# REST Endpoints: Provider Profile, Kill Switch, Telemetry & Cheat Simulation
# ---------------------------------------------------------------------------
@app.put("/api/provider/profile")
def update_provider_profile(
    req: ProviderProfileUpdate,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if current_user["role"] != "provider":
        raise HTTPException(status_code=403, detail="Only provider accounts can update provider availability")
    pid = current_user["user_id"]
    now = time.time()
    with get_db() as conn:
        existing = row_to_dict(
            conn.execute("SELECT * FROM provider_profiles WHERE provider_id = ?", (pid,)).fetchone()
        )
        if not existing:
            conn.execute(
                """
                INSERT INTO provider_profiles (provider_id, gpu_name, vram_gb, ram_gb, cpu_cores, avail_start, avail_end, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    req.gpu_name or "Detected Device",
                    req.vram_gb if req.vram_gb is not None else 0.0,
                    req.ram_gb if req.ram_gb is not None else 8.0,
                    req.cpu_cores if req.cpu_cores is not None else 4,
                    req.avail_start,
                    req.avail_end,
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE provider_profiles
                SET gpu_name = COALESCE(?, gpu_name),
                    vram_gb = COALESCE(?, vram_gb),
                    ram_gb = COALESCE(?, ram_gb),
                    cpu_cores = COALESCE(?, cpu_cores),
                    avail_start = ?,
                    avail_end = ?,
                    updated_at = ?
                WHERE provider_id = ?
                """,
                (
                    req.gpu_name,
                    req.vram_gb,
                    req.ram_gb,
                    req.cpu_cores,
                    req.avail_start,
                    req.avail_end,
                    now,
                    pid,
                ),
            )
        # Also sync active booking slots for this provider if they changed their availability window
        conn.execute(
            "UPDATE bookings SET slot_start = ?, slot_end = ? WHERE provider_id = ? AND status = 'active'",
            (req.avail_start, req.avail_end, pid),
        )
        updated = row_to_dict(
            conn.execute("SELECT * FROM provider_profiles WHERE provider_id = ?", (pid,)).fetchone()
        )

    add_event_log(
        "INFO",
        f"Provider '{current_user['username']}' updated available time window to {req.avail_start}–{req.avail_end}",
        provider_id=pid,
    )
    return {"profile": updated}


@app.post("/api/provider/killswitch")
async def toggle_killswitch(
    req: KillSwitchRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    if current_user["role"] != "provider":
        raise HTTPException(status_code=403, detail="Only provider accounts can toggle the kill switch")
    pid = current_user["user_id"]
    paused_int = 1 if req.paused else 0

    with get_db() as conn:
        conn.execute(
            "UPDATE provider_profiles SET paused = ?, updated_at = ? WHERE provider_id = ?",
            (paused_int, time.time(), pid),
        )

    # Immediately notify all connected workers belonging to this provider
    for w in list(connected_workers.values()):
        if w.provider_id == pid:
            w.paused = req.paused
            if req.paused and w.busy and w.current_task_id:
                # Re-queue in-flight task immediately
                _reset_task_to_pending(w.current_job_id, w.current_task_id, increment_retry=False)
                w.busy = False
                w.current_task_id = None
                w.current_job_id = None
            try:
                enc = encrypt_envelope({"type": "control", "action": "pause" if req.paused else "resume"})
                await w.websocket.send_json({"encrypted": enc})
            except Exception:
                pass

    state_label = "PAUSED (Kill Switch Engaged — No tasks will be dispatched)" if req.paused else "ACTIVE (Resumed accepting tasks)"
    add_event_log("WARN" if req.paused else "INFO", f"Provider '{current_user['username']}' switched state to: {state_label}", provider_id=pid)
    return {"paused": req.paused, "message": state_label}


@app.post("/api/provider/simulate-cheat")
def trigger_cheat_simulation(current_user: Dict[str, Any] = Depends(get_current_user)):
    """
    Demo button in Provider UI: arms a one-shot corrupted tensor return on the next task
    so the audience can watch the Coordinator's Anti-Cheat Verifier catch it live!
    """
    pid = current_user["user_id"]
    armed_workers = []
    for w in connected_workers.values():
        if w.provider_id == pid:
            w.cheat_mode = True
            armed_workers.append(w.worker_id)
    if not armed_workers:
        raise HTTPException(status_code=400, detail="Connect at least one worker agent first to test anti-cheat")
    add_event_log(
        "WARN",
        f"Armed one-shot Byzantine/corrupted tensor test on worker(s): {', '.join(armed_workers)}",
        provider_id=pid,
    )
    return {"armed_workers": armed_workers}


# ---------------------------------------------------------------------------
# REST Endpoints: Live Dashboard State (Workers, Ledger, Events)
# ---------------------------------------------------------------------------
@app.get("/api/state")
def get_live_state(provider_id: Optional[int] = Query(None)):
    with get_db() as conn:
        users = rows_to_list(
            conn.execute("SELECT id, username, role, balance FROM users ORDER BY id ASC").fetchall()
        )
        jobs = rows_to_list(
            conn.execute(
                """
                SELECT j.*, u.username as company_name
                FROM jobs j
                JOIN users u ON u.id = j.company_id
                ORDER BY j.id DESC
                """
            ).fetchall()
        )
        bookings = rows_to_list(
            conn.execute(
                """
                SELECT b.*, u.username as provider_name
                FROM bookings b
                JOIN users u ON u.id = b.provider_id
                ORDER BY b.id ASC
                """
            ).fetchall()
        )
        profiles = rows_to_list(conn.execute("SELECT * FROM provider_profiles").fetchall())
        ledger = rows_to_list(
            conn.execute(
                """
                SELECT l.*, u_comp.username as company_name, u_prov.username as provider_name
                FROM ledger l
                JOIN users u_comp ON u_comp.id = l.company_id
                JOIN users u_prov ON u_prov.id = l.provider_id
                ORDER BY l.id DESC LIMIT 40
                """
            ).fetchall()
        )

    bookings_by_job: Dict[int, List[Dict[str, Any]]] = {}
    for b in bookings:
        bookings_by_job.setdefault(b["job_id"], []).append(b)

    for j in jobs:
        j["config"] = json.loads(j.get("config_json") or "{}")
        j["metrics"] = json.loads(j.get("metrics_json") or "[]")
        j["result"] = json.loads(j["result_json"]) if j.get("result_json") else None
        j["bookings"] = bookings_by_job.get(j["id"], [])

    workers_list = [w.to_dict() for w in connected_workers.values()]
    logs = provider_logs.get(provider_id, global_events[:50]) if provider_id else global_events[:50]

    return {
        "server_time_hhmm": datetime.datetime.now().strftime("%H:%M"),
        "lan_ip": get_lan_ip(),
        "port": get_server_port(),
        "company_api_key": COMPANY_API_KEY,
        "company_server_url": CONFIGURED_COMPANY_SERVER_URL,
        "company_server_dumps": company_server_dumps[:25],
        "users": users,
        "profiles": profiles,
        "jobs": jobs,
        "workers": workers_list,
        "ledger": ledger,
        "events": logs,
    }


# ---------------------------------------------------------------------------
# REST Endpoints: External Company Server Connector & Calculation Dump Bridge
# ---------------------------------------------------------------------------
def _ingest_company_calculation_dump(
    title: str,
    task_type: str,
    price_per_hour: float,
    hours_needed: float,
    config: Dict[str, Any],
    source_server: str,
    callback_url: Optional[str] = None,
    auto_dispatch: bool = True,
) -> Dict[str, Any]:
    if task_type not in ALLOWED_TASK_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Task type '{task_type}' rejected. Only signed whitelisted types allowed: {sorted(list(ALLOWED_TASK_TYPES))}",
        )
    if callback_url:
        config["callback_url"] = callback_url
    config["source_server"] = source_server

    now = time.time()
    with get_db() as conn:
        comp = row_to_dict(
            conn.execute("SELECT id, username FROM users WHERE role = 'company' ORDER BY id ASC LIMIT 1").fetchone()
        )
        company_id = comp["id"] if comp else 1

        # Determine if an idle provider PC is available so we can route directly if auto_dispatch is enabled
        initial_status = "open"
        routed_provider_id = None
        routed_provider_name = None

        if auto_dispatch:
            # Find a provider that has a connected dedicated GPU worker AND does NOT already have another running/booked job
            gpu_provider_ids = {w.provider_id for w in connected_workers.values() if w.specs.get("has_gpu") and not w.paused}
            providers = rows_to_list(conn.execute("SELECT id, username FROM users WHERE role = 'provider'").fetchall())
            for p in providers:
                if p["id"] not in gpu_provider_ids:
                    continue
                busy_job = conn.execute(
                    """
                    SELECT b.job_id FROM bookings b
                    JOIN jobs j ON j.id = b.job_id
                    WHERE b.provider_id = ? AND b.status = 'active' AND j.status IN ('booked', 'running')
                    """,
                    (p["id"],),
                ).fetchone()
                if not busy_job:
                    routed_provider_id = p["id"]
                    routed_provider_name = p["username"]
                    initial_status = "booked"
                    break

        cur = conn.execute(
            """
            INSERT INTO jobs (
                company_id, title, task_type, price_per_hour, hours_needed,
                window_start, window_end, config_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, '00:00', '23:59', ?, ?, ?)
            """,
            (
                company_id,
                title,
                task_type,
                price_per_hour,
                hours_needed,
                json.dumps(config),
                initial_status,
                now,
            ),
        )
        job_id = cur.lastrowid

        if routed_provider_id is not None:
            conn.execute(
                """
                INSERT INTO bookings (job_id, provider_id, booked_hours, slot_start, slot_end, status, created_at)
                VALUES (?, ?, ?, '00:00', '23:59', 'active', ?)
                """,
                (job_id, routed_provider_id, hours_needed, now),
            )

        job_row = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    state = initialize_workload_for_job(job_row)

    dump_record = {
        "dump_id": f"dump-{job_id}-{int(now) % 10000}",
        "job_id": job_id,
        "title": title,
        "task_type": task_type,
        "total_tasks": len(state.tasks),
        "source_server": source_server,
        "callback_url": callback_url or "Portal Live Outbox + /api/company-server/mock-receiver",
        "routed_to_provider": routed_provider_name or "Queued in Provider Marketplace",
        "status": "dispatched_to_customer_pc" if routed_provider_id else "queued_for_customer_pc",
        "dumped_at": datetime.datetime.now().strftime("%H:%M:%S"),
        "completed_at": None,
        "computed_by_pc": None,
        "output_summary": None,
    }
    company_server_dumps.insert(0, dump_record)

    route_msg = (
        f"Auto-routed directly to Customer PC ({routed_provider_name}) for immediate execution!"
        if routed_provider_name
        else "Queued in Provider Marketplace (Customer PC currently busy on another job)."
    )
    add_event_log(
        "INFO",
        f"Company Server [{source_server}] dumped calculation '{title}' (Job #{job_id}, {len(state.tasks)} tasks). {route_msg}",
        provider_id=routed_provider_id,
        job_id=job_id,
    )
    return dump_record


@app.post("/api/company-server/ingest")
@app.post("/jobs/submit")
def api_company_server_ingest(
    req: CompanyServerIngestRequest,
    x_api_key: Optional[str] = Header(None),
):
    """
    Webhook / Ingest API where an external Company Server (Laptop C) can directly POST/dump a calculation
    (matrices A & B or neural network training dataset) onto NEXUS COMPUTE.
    Requires `X-API-Key` header (or `api_key` in body).
    """
    provided_key = x_api_key or req.api_key
    if provided_key != COMPANY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid Company Server API Key")

    cfg = dict(req.config or {})
    if req.matrix_a and req.matrix_b:
        cfg["custom_a"] = req.matrix_a
        cfg["custom_b"] = req.matrix_b
        cfg["matrix_size"] = len(req.matrix_a)
        cfg["grid_size"] = min(int(cfg.get("grid_size", 2)), len(req.matrix_a))
    if req.training_samples:
        cfg["custom_samples"] = req.training_samples

    record = _ingest_company_calculation_dump(
        title=req.title,
        task_type=req.task_type,
        price_per_hour=req.price_per_hour,
        hours_needed=req.hours_needed,
        config=cfg,
        source_server=req.callback_url or "External Company Server Push (POST /api/company-server/ingest)",
        callback_url=req.callback_url,
        auto_dispatch=True,
    )
    return {
        "status": "ingested_and_dispatched",
        "job_id": record["job_id"],
        "dump": record,
        "result_poll_url": f"/jobs/{record['job_id']}/result",
    }


@app.get("/jobs/{job_id}/result")
@app.get("/api/jobs/{job_id}/result")
def get_job_result_for_company_server(
    job_id: int,
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Query(None),
):
    """
    Polling endpoint for external Company Servers (Laptop C).
    Authenticated via `X-API-Key` header (or `?api_key=...`).
    Returns live job progress while running, and the verified output once completed.
    """
    provided_key = x_api_key or api_key
    if provided_key != COMPANY_API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key for Company Server")

    with get_db() as conn:
        job = row_to_dict(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        if not job:
            raise HTTPException(status_code=404, detail=f"Job #{job_id} not found")
        tasks = rows_to_list(
            conn.execute(
                "SELECT assigned_worker_id, status FROM tasks WHERE job_id = ?", (job_id,)
            ).fetchall()
        )

    workers_used = sorted({t["assigned_worker_id"] for t in tasks if t.get("assigned_worker_id")})
    result_obj = json.loads(job["result_json"]) if job.get("result_json") else None
    metrics_obj = json.loads(job.get("metrics_json") or "[]")

    return {
        "job_id": job["id"],
        "title": job["title"],
        "task_type": job["task_type"],
        "status": job["status"],
        "completed_tasks": job["completed_tasks"],
        "total_tasks": job["total_tasks"],
        "verified_count": job["verified_count"],
        "cheating_detected": job["cheating_detected"],
        "total_compute_seconds": round(job["total_compute_sec"], 4),
        "total_cost_usd": round(job["total_cost"], 6),
        "workers_used": workers_used,
        "metrics": metrics_obj,
        "result": result_obj,
    }


@app.post("/api/company-server/connect-and-pull")
async def api_connect_company_server_and_pull(
    req: ConnectCompanyServerRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Called from the Company Portal UI: connects outbound to the Company's remote server URL (Laptop C),
    fetches the calculation dump JSON, dispatches it to the Customer's PC, and returns the live tracking record.
    """
    if current_user["role"] != "company":
        raise HTTPException(status_code=403, detail="Only company accounts can connect external company servers")

    server_url = req.server_url.strip()
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(server_url)
            resp.raise_for_status()
            remote_data = resp.json()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to connect to Company Server at '{server_url}': {exc}",
        )

    title = remote_data.get("title", "Remote Company Server Calculation Dump")
    task_type = remote_data.get("task_type", "matmul_chunk")
    cfg = remote_data.get("config", {})
    if "matrix_a" in remote_data and "matrix_b" in remote_data:
        cfg["custom_a"] = remote_data["matrix_a"]
        cfg["custom_b"] = remote_data["matrix_b"]
        cfg["matrix_size"] = len(remote_data["matrix_a"])
        cfg["grid_size"] = min(int(cfg.get("grid_size", 2)), len(remote_data["matrix_a"]))
    if "training_samples" in remote_data:
        cfg["custom_samples"] = remote_data["training_samples"]

    cb_url = (req.callback_url or remote_data.get("callback_url") or "").strip() or None

    record = _ingest_company_calculation_dump(
        title=title,
        task_type=task_type,
        price_per_hour=req.price_per_hour,
        hours_needed=float(remote_data.get("hours_needed", 1.0)),
        config=cfg,
        source_server=server_url,
        callback_url=cb_url,
        auto_dispatch=req.auto_dispatch_to_provider,
    )
    return {"status": "pulled_from_company_server", "dump": record}


@app.get("/api/company-server/mock-workload")
def api_mock_company_server_workload(kind: str = Query("matmul")):
    """
    Simulates an AI Company's internal production server endpoint that holds a pending tensor calculation
    ready to be dumped onto NEXUS COMPUTE.
    """
    if kind == "training":
        return {
            "company_server": "prod-ml-cluster-01.neurocorp.internal",
            "title": "[Server Dump] Customer Churn Neural Net Batch Backprop (8 Rounds)",
            "task_type": "gradient_step",
            "hours_needed": 1.0,
            "config": {"num_rounds": 8, "tasks_per_round": 2, "batch_size": 64, "lr": 0.28, "repeats": 100},
            "training_samples": [
                [1.4, -0.5, 1.2, -0.4, 0],
                [-0.5, 1.6, -0.4, 1.5, 1],
                [-0.4, -0.5, 1.5, -0.6, 2],
                [-0.6, -0.4, -0.5, 1.7, 3],
                [1.5, -0.3, 1.1, -0.5, 0],
                [-0.3, 1.4, -0.5, 1.3, 1],
                [-0.5, -0.6, 1.6, -0.4, 2],
                [-0.4, -0.5, -0.3, 1.6, 3],
            ],
        }
    return {
        "company_server": "quant-tensor-node.neurocorp.internal",
        "title": "[Server Dump] 4×4 Covariance Matrix Transform (A × B)",
        "task_type": "matmul_chunk",
        "hours_needed": 0.5,
        "config": {"grid_size": 2, "repeats": 250},
        "matrix_a": [
            [3.0, 1.0, 4.0, 2.0],
            [0.0, 5.0, 2.0, 1.0],
            [2.0, 3.0, 6.0, 0.0],
            [1.0, 4.0, 0.0, 5.0],
        ],
        "matrix_b": [
            [2.0, 0.0, 1.0, 3.0],
            [1.0, 4.0, 2.0, 0.0],
            [0.0, 2.0, 5.0, 1.0],
            [3.0, 1.0, 0.0, 4.0],
        ],
    }


@app.post("/api/company-server/mock-receiver")
def api_mock_company_server_receiver(payload: Dict[str, Any]):
    """
    Simulates the AI Company's receiving webhook server that accepts the final computed output
    sent back by the Customer's PC.
    """
    job_id = payload.get("job_id")
    for d in company_server_dumps:
        if d.get("job_id") == job_id:
            d["webhook_delivered"] = True
            d["webhook_received_at"] = datetime.datetime.now().strftime("%H:%M:%S")
    return {"received": True, "job_id": job_id}


# ---------------------------------------------------------------------------
# WebSocket Endpoint for Outbound Worker Agents (Laptop B -> Laptop A)
# ---------------------------------------------------------------------------
@app.websocket("/ws/worker")
async def worker_websocket_endpoint(
    websocket: WebSocket,
    token: str = Query(...),
    worker_id: str = Query("worker-1"),
):
    await websocket.accept()
    try:
        claims = decode_jwt(token)
        if claims.get("role") != "provider":
            await websocket.close(code=4003, reason="Only provider tokens can connect as worker agents")
            return
    except Exception:
        await websocket.close(code=4001, reason="Invalid JWT token")
        return

    provider_id = int(claims["user_id"])
    provider_username = str(claims["username"])

    worker = ConnectedWorker(
        worker_id=worker_id,
        provider_id=provider_id,
        provider_username=provider_username,
        websocket=websocket,
    )

    # Check if provider currently has kill switch paused in DB
    with get_db() as conn:
        prof = row_to_dict(
            conn.execute("SELECT * FROM provider_profiles WHERE provider_id = ?", (provider_id,)).fetchone()
        )
        if prof and prof.get("paused"):
            worker.paused = True

    connected_workers[worker_id] = worker
    add_event_log(
        "INFO",
        f"Worker agent '{worker_id}' connected outbound for provider '{provider_username}'",
        provider_id=provider_id,
    )

    try:
        while True:
            raw_msg = await websocket.receive_json()
            if "encrypted" not in raw_msg:
                add_event_log(
                    "SECURITY",
                    f"Rejected unencrypted message from {worker_id}",
                    provider_id=provider_id,
                )
                continue

            msg = decrypt_envelope(raw_msg["encrypted"])
            mtype = msg.get("type")

            if mtype == "register_hardware":
                specs = msg.get("specs", {})
                privacy = msg.get("privacy_proof", {})
                worker.specs.update(specs)
                worker.privacy_proof.update(privacy)

                is_dedicated_gpu = (
                    bool(specs.get("has_gpu"))
                    and specs.get("device") == "cuda"
                    and float(specs.get("vram_gb", 0.0)) >= 1.0
                )
                if not is_dedicated_gpu:
                    reason = (
                        f"HARDWARE REJECTED: Disconnected worker '{worker_id}' "
                        f"({specs.get('gpu_name', 'CPU-Only')}, VRAM={specs.get('vram_gb', 0)} GB) — "
                        f"Dedicated GPU (>= 1 GB VRAM) strictly required."
                    )
                    add_event_log("SECURITY", reason, provider_id=provider_id)
                    connected_workers.pop(worker_id, None)
                    try:
                        await websocket.close(code=4004, reason="No dedicated GPU detected — CPU-only laptops are blocked")
                    except Exception:
                        pass
                    return

                with get_db() as conn:
                    conn.execute(
                        """
                        UPDATE provider_profiles
                        SET gpu_name = ?, vram_gb = ?, ram_gb = ?, cpu_cores = ?, isolation_mode = ?, updated_at = ?
                        WHERE provider_id = ?
                        """,
                        (
                            specs.get("gpu_name", "CPU/GPU"),
                            float(specs.get("vram_gb", 0.0)),
                            float(specs.get("ram_gb", 8.0)),
                            int(specs.get("cpu_cores", 4)),
                            privacy.get("isolation_mode", "restricted_subprocess"),
                            time.time(),
                            provider_id,
                        ),
                    )
                add_event_log(
                    "INFO",
                    f"Hardware auto-detected for {worker_id}: {specs.get('gpu_name')} | RAM: {specs.get('ram_gb')} GB | Sandbox: {privacy.get('isolation_mode')}",
                    provider_id=provider_id,
                )

            elif mtype == "telemetry":
                worker.telemetry.update(msg.get("telemetry", {}))
                worker.telemetry["updated_at"] = time.time()

            elif mtype == "task_result":
                await handle_worker_task_result(worker, msg)

            elif mtype == "security_rejection":
                reason = msg.get("reason", "Unknown security policy violation")
                tid = msg.get("task_id")
                jid = msg.get("job_id")
                worker.busy = False
                worker.current_task_id = None
                worker.current_job_id = None
                add_event_log(
                    "SECURITY",
                    f"Worker {worker_id} blocked task {tid}: {reason}",
                    provider_id=provider_id,
                    job_id=jid,
                    task_id=tid,
                )

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[WS Error {worker_id}] {exc}")
    finally:
        if worker.busy and worker.current_task_id:
            _reset_task_to_pending(worker.current_job_id, worker.current_task_id, increment_retry=False)
        connected_workers.pop(worker_id, None)
        add_event_log(
            "WARN",
            f"Worker agent '{worker_id}' disconnected.",
            provider_id=provider_id,
        )


# ---------------------------------------------------------------------------
# Serve Web UI Portals (Company Portal & Provider Portal)
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/company")
def serve_company_portal():
    return FileResponse(WEB_DIR / "company.html")


@app.get("/provider")
def serve_provider_portal():
    return FileResponse(WEB_DIR / "provider.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
