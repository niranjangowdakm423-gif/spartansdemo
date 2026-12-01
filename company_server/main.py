"""
Standalone AI Company Backend Server ("company_server") — Runs on Laptop C.
Integrates with the Nexus Compute Coordinator (Laptop A) over the LAN/hotspot.

Flow:
1. Company Server submits a calculation (`POST /submit-workload`) to `{COORDINATOR_URL}/api/company-server/ingest`
   with `X-API-Key: {COMPANY_API_KEY}` and `callback_url: {PUBLIC_URL}/webhook/result`.
2. Coordinator dispatches signed numeric tensor blocks to a GPU Provider PC (Laptop B).
3. Company Server retrieves the result via BOTH methods:
   a) Polling (primary): background task polls `GET {COORDINATOR_URL}/jobs/{job_id}/result` until complete.
   b) Webhook (secondary): `POST /webhook/result` receives the Coordinator's push notification with retry.
4. Company Server verifies the returned result locally with NumPy (`MATCH` / `MISMATCH`) and logs the full lifecycle.

Zero hardcoded 127.0.0.1! Configure via environment variables or CLI flags:
  COORDINATOR_URL   (or --coordinator)  e.g. http://10.168.20.38:8080
  COMPANY_API_KEY   (or --api-key)      default: gpushare-company-live-key-2026
  PUBLIC_URL        (or --public-url)   auto-detected from Laptop C's LAN IP + port if omitted
  PORT              (or --port)         default: 8080
"""
import argparse
import asyncio
import datetime
import os
import socket
import time
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


def detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "0.0.0.0"


# Runtime configuration (populated from env vars and optionally overridden by CLI args in __main__)
CONFIG: Dict[str, Any] = {
    "coordinator_url": os.environ.get("COORDINATOR_URL", "").rstrip("/"),
    "api_key": os.environ.get("COMPANY_API_KEY", "gpushare-company-live-key-2026"),
    "port": int(os.environ.get("COMPANY_SERVER_PORT", os.environ.get("PORT", "8080"))),
    "public_url": os.environ.get("PUBLIC_URL", "").rstrip("/"),
}


def get_public_url() -> str:
    if CONFIG["public_url"]:
        return CONFIG["public_url"]
    return f"http://{detect_lan_ip()}:{CONFIG['port']}"


def get_coordinator_url() -> str:
    if CONFIG["coordinator_url"]:
        return CONFIG["coordinator_url"]
    # If not set, fall back to env in case it was set after import
    env_url = os.environ.get("COORDINATOR_URL", "").rstrip("/")
    if env_url:
        CONFIG["coordinator_url"] = env_url
        return env_url
    raise HTTPException(
        status_code=500,
        detail="COORDINATOR_URL is not configured! Start company_server with --coordinator http://<LAPTOP_A_IP>:<PORT> or set COORDINATOR_URL env var.",
    )


app = FastAPI(title="AI Company Backend Server (Laptop C)", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SubmitWorkloadRequest(BaseModel):
    title: str = "Laptop C Quant Tensor Calculation (A × B)"
    task_type: str = Field(default="matmul_chunk", description="'matmul_chunk' or 'gradient_step'")
    price_per_hour: float = Field(default=4.80, gt=0)
    hours_needed: float = Field(default=1.0, gt=0)
    matrix_a: Optional[List[List[float]]] = None
    matrix_b: Optional[List[List[float]]] = None
    training_samples: Optional[List[List[float]]] = None
    config: Dict[str, Any] = Field(default_factory=dict)


# In-memory job tracker & event logs on Laptop C
tracked_jobs: Dict[int, Dict[str, Any]] = {}
server_logs: List[Dict[str, str]] = []


def log_step(stage: str, message: str, job_id: Optional[int] = None):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    prefix = f"[Job #{job_id}] " if job_id is not None else ""
    line = f"[{ts}] [{stage}] {prefix}{message}"
    print(line, flush=True)
    server_logs.insert(0, {"time": ts, "stage": stage, "job_id": str(job_id or ""), "message": message})
    if len(server_logs) > 120:
        server_logs.pop()


def verify_result_locally(record: Dict[str, Any], result_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    Independently verifies the GPU Provider's returned result on Laptop C using NumPy.
    Returns {"verdict": "MATCH" | "MISMATCH", "detail": str, "max_error": float | None}.
    """
    task_type = record["task_type"]

    if task_type == "matmul_chunk":
        mat_a = record.get("matrix_a")
        mat_b = record.get("matrix_b")
        returned_c = result_obj.get("full_result_matrix_c") or result_obj.get("c_top_left_4x4")
        if mat_a is None or mat_b is None or returned_c is None:
            return {"verdict": "MISMATCH", "detail": "Missing input matrices or returned C matrix", "max_error": None}
        a_np = np.array(mat_a, dtype=np.float32)
        b_np = np.array(mat_b, dtype=np.float32)
        expected_c = a_np @ b_np
        got_c = np.array(returned_c, dtype=np.float32)
        # Align top-left slice if expected matrix is larger than 32x32 preview
        r = min(expected_c.shape[0], got_c.shape[0])
        c = min(expected_c.shape[1], got_c.shape[1])
        max_err = float(np.max(np.abs(expected_c[:r, :c] - got_c[:r, :c])))
        is_match = bool(np.allclose(expected_c[:r, :c], got_c[:r, :c], atol=1e-2, rtol=1e-2))
        verdict = "MATCH" if is_match else "MISMATCH"
        detail = f"Local NumPy recomputation {verdict} (shape {r}×{c}, max_abs_error={max_err:.2e})"
        return {"verdict": verdict, "detail": detail, "max_error": max_err}

    elif task_type == "gradient_step":
        weights = result_obj.get("trained_weights")
        loss_hist = result_obj.get("loss_history") or []
        if not weights or not loss_hist:
            return {"verdict": "MISMATCH", "detail": "Missing trained weights or loss history", "max_error": None}
        all_finite = all(np.all(np.isfinite(np.array(v, dtype=np.float32))) for v in weights.values())
        first_loss = float(loss_hist[0]["loss"])
        final_loss = float(loss_hist[-1]["loss"])
        final_acc = float(result_obj.get("final_accuracy_pct", 0.0))
        is_match = all_finite and (final_loss <= first_loss + 0.05)
        verdict = "MATCH" if is_match else "MISMATCH"
        detail = (
            f"Weights finite={all_finite} | Loss {first_loss:.4f} -> {final_loss:.4f} | "
            f"Final Accuracy: {final_acc:.1f}% -> {verdict}"
        )
        return {"verdict": verdict, "detail": detail, "max_error": 0.0}

    return {"verdict": "MISMATCH", "detail": f"Unknown task_type {task_type}", "max_error": None}


def record_received_result(job_id: int, result_obj: Dict[str, Any], channel: str, workers_used: Optional[List[str]] = None):
    record = tracked_jobs.get(job_id)
    if not record:
        # Job was pulled externally by Coordinator; create a tracking entry so webhook still displays cleanly
        record = {
            "job_id": job_id,
            "title": result_obj.get("title", f"Job #{job_id}"),
            "task_type": result_obj.get("workload", "matmul_chunk").split()[0],
            "status": "completed",
            "stage": "RESULT_RECEIVED",
            "submitted_at": datetime.datetime.now().strftime("%H:%M:%S"),
            "received_channels": [],
            "workers_used": workers_used or [],
            "verification": None,
            "result": None,
        }
        tracked_jobs[job_id] = record

    if channel not in record["received_channels"]:
        record["received_channels"].append(channel)
    if workers_used:
        record["workers_used"] = workers_used

    record["result"] = result_obj
    record["status"] = "completed"
    record["completed_at"] = datetime.datetime.now().strftime("%H:%M:%S")

    if record.get("verification") is None:
        if record.get("matrix_a") is not None or record["task_type"] == "gradient_step":
            ver = verify_result_locally(record, result_obj)
        else:
            ver = {
                "verdict": "MATCH" if result_obj.get("full_matrix_verified", True) else "MISMATCH",
                "detail": f"Coordinator verified output (max_err={result_obj.get('full_matrix_max_error_vs_local')})",
                "max_error": result_obj.get("full_matrix_max_error_vs_local"),
            }
        record["verification"] = ver
        record["stage"] = f"VERIFIED_{ver['verdict']}"
        log_step(
            f"VERIFY:{ver['verdict']}",
            f"Result received via {channel.upper()} — {ver['detail']}",
            job_id=job_id,
        )
    else:
        log_step(
            "RESULT_SYNC",
            f"Also confirmed result via secondary channel ({channel.upper()}) — already verified {record['verification']['verdict']}",
            job_id=job_id,
        )


async def poll_job_until_complete(job_id: int, coordinator_url: str, api_key: str):
    """
    Primary Result Retrieval: polls `GET {COORDINATOR_URL}/jobs/{job_id}/result` every 1.0s
    with `X-API-Key` until the Provider PC finishes the calculation.
    """
    poll_url = f"{coordinator_url}/jobs/{job_id}/result"
    headers = {"X-API-Key": api_key}
    last_progress = (-1, -1)

    for _ in range(300):  # Poll up to 5 minutes
        await asyncio.sleep(1.0)
        rec = tracked_jobs.get(job_id)
        if not rec:
            return
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.get(poll_url, headers=headers)
            if resp.status_code != 200:
                continue
            data = resp.json()
            status = data.get("status")
            done = int(data.get("completed_tasks", 0))
            total = int(data.get("total_tasks", 0))
            rec["completed_tasks"] = done
            rec["total_tasks"] = total
            rec["total_cost_usd"] = data.get("total_cost_usd", 0.0)
            rec["workers_used"] = data.get("workers_used", [])

            if status in ("booked", "running") and (done, total) != last_progress:
                last_progress = (done, total)
                rec["status"] = status
                rec["stage"] = "PROVIDER_COMPUTING"
                w_label = ", ".join(rec["workers_used"]) if rec["workers_used"] else "waiting for GPU provider"
                log_step(
                    "PROVIDER_COMPUTING",
                    f"Polling {poll_url} -> {done}/{total} tasks complete (Provider: {w_label})",
                    job_id=job_id,
                )

            if status == "completed" and data.get("result"):
                record_received_result(
                    job_id=job_id,
                    result_obj=data["result"],
                    channel="polling",
                    workers_used=data.get("workers_used"),
                )
                return
        except Exception as exc:
            log_step("POLL_WARN", f"Poll retry for {poll_url}: {exc}", job_id=job_id)


@app.on_event("startup")
async def on_startup():
    lan_ip = detect_lan_ip()
    pub = get_public_url()
    coord = CONFIG["coordinator_url"] or "(not set — pass --coordinator or COORDINATOR_URL)"
    print("==============================================================================")
    print(" AI Company Backend Server (Laptop C) — Standalone Nexus Compute Client")
    print("------------------------------------------------------------------------------")
    print(f" Bound Address   : 0.0.0.0:{CONFIG['port']}")
    print(f" Laptop C LAN IP : {lan_ip}")
    print(f" PUBLIC_URL      : {pub}")
    print(f" COORDINATOR_URL : {coord}")
    print(f" Webhook Receiver: {pub}/webhook/result")
    print(f" Live Status UI  : {pub}/")
    print("==============================================================================", flush=True)


@app.post("/submit-workload")
async def submit_workload(req: SubmitWorkloadRequest):
    """
    Accepts a matmul or gradient-step payload (tensors as JSON), calls the Coordinator's
    job-create/ingest API with `X-API-Key`, and starts polling `GET {COORDINATOR_URL}/jobs/{id}/result`
    while also registering `{PUBLIC_URL}/webhook/result` for push delivery.
    """
    coord_url = get_coordinator_url()
    pub_url = get_public_url()
    callback_url = f"{pub_url}/webhook/result"

    # Provide clean default tensors if caller didn't supply them
    mat_a = req.matrix_a
    mat_b = req.matrix_b
    samples = req.training_samples
    cfg = dict(req.config or {})

    if req.task_type == "matmul_chunk":
        if mat_a is None or mat_b is None:
            mat_a = [
                [3.0, 1.0, 4.0, 2.0],
                [0.0, 5.0, 2.0, 1.0],
                [2.0, 3.0, 6.0, 0.0],
                [1.0, 4.0, 0.0, 5.0],
            ]
            mat_b = [
                [2.0, 0.0, 1.0, 3.0],
                [1.0, 4.0, 2.0, 0.0],
                [0.0, 2.0, 5.0, 1.0],
                [3.0, 1.0, 0.0, 4.0],
            ]
        cfg.setdefault("grid_size", 2)
        cfg.setdefault("repeats", 10)
    elif req.task_type == "gradient_step":
        if samples is None:
            samples = [
                [1.4, -0.5, 1.2, -0.4, 0],
                [-0.5, 1.6, -0.4, 1.5, 1],
                [-0.4, -0.5, 1.5, -0.6, 2],
                [-0.6, -0.4, -0.5, 1.7, 3],
                [1.5, -0.3, 1.1, -0.5, 0],
                [-0.3, 1.4, -0.5, 1.3, 1],
                [-0.5, -0.6, 1.6, -0.4, 2],
                [-0.4, -0.5, -0.3, 1.6, 3],
            ]
        cfg.setdefault("num_rounds", 8)
        cfg.setdefault("tasks_per_round", 2)
        cfg.setdefault("batch_size", 64)
        cfg.setdefault("lr", 0.28)
        cfg.setdefault("repeats", 5)

    ingest_url = f"{coord_url}/api/company-server/ingest"
    body = {
        "title": req.title,
        "task_type": req.task_type,
        "price_per_hour": req.price_per_hour,
        "hours_needed": req.hours_needed,
        "callback_url": callback_url,
        "matrix_a": mat_a,
        "matrix_b": mat_b,
        "training_samples": samples,
        "config": cfg,
    }
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": CONFIG["api_key"],
    }

    log_step("WORKLOAD_SENT", f"Dumping '{req.title}' ({req.task_type}) -> {ingest_url}")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(ingest_url, json=body, headers=headers)
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=f"Coordinator rejected workload: {resp.text}")
        data = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        log_step("ERROR", f"Could not reach Coordinator at {ingest_url}: {exc}")
        raise HTTPException(status_code=502, detail=f"Failed to connect to Coordinator ({ingest_url}): {exc}")

    job_id = int(data["job_id"])
    dump = data.get("dump", {})
    record = {
        "job_id": job_id,
        "title": req.title,
        "task_type": req.task_type,
        "status": "dispatched",
        "stage": "JOB_CREATED",
        "submitted_at": datetime.datetime.now().strftime("%H:%M:%S"),
        "completed_at": None,
        "completed_tasks": 0,
        "total_tasks": dump.get("total_tasks", 0),
        "total_cost_usd": 0.0,
        "matrix_a": mat_a,
        "matrix_b": mat_b,
        "received_channels": [],
        "workers_used": [],
        "verification": None,
        "result": None,
        "coordinator_url": coord_url,
        "callback_url": callback_url,
    }
    tracked_jobs[job_id] = record
    log_step(
        "JOB_CREATED",
        f"Coordinator accepted dump as Job #{job_id} ({record['total_tasks']} tasks). Polling {coord_url}/jobs/{job_id}/result + listening at {callback_url}",
        job_id=job_id,
    )

    # Start background polling task (Primary retrieval method)
    asyncio.create_task(poll_job_until_complete(job_id, coord_url, CONFIG["api_key"]))

    return {
        "status": "submitted",
        "job_id": job_id,
        "poll_endpoint": f"{coord_url}/jobs/{job_id}/result",
        "webhook_callback": callback_url,
    }


@app.post("/webhook/result")
async def receive_webhook_result(payload: Dict[str, Any]):
    """
    Secondary Result Retrieval: called directly by the Nexus Compute Coordinator (with retry)
    as soon as the GPU Provider finishes the job.
    """
    job_id = int(payload.get("job_id", 0))
    output = payload.get("output") or {}
    worker_id = payload.get("executed_by_customer_pc")
    log_step(
        "WEBHOOK_RECEIVED",
        f"Coordinator pushed finished output via POST /webhook/result (computed by {worker_id})",
        job_id=job_id,
    )
    record_received_result(
        job_id=job_id,
        result_obj=output,
        channel="webhook",
        workers_used=[worker_id] if worker_id else None,
    )
    return {"received": True, "job_id": job_id}


@app.get("/workload")
def get_preset_workload(kind: str = Query("matmul")):
    """
    Allows the Nexus Compute Company Portal on Laptop A to pull a workload directly from Laptop C,
    automatically tagging Laptop C's real `{PUBLIC_URL}/webhook/result` as the callback.
    """
    pub_url = get_public_url()
    if kind == "training":
        return {
            "company_server": pub_url,
            "title": "[Laptop C Server] Neural Net Churn Classifier (8 Rounds)",
            "task_type": "gradient_step",
            "hours_needed": 1.0,
            "callback_url": f"{pub_url}/webhook/result",
            "config": {"num_rounds": 8, "tasks_per_round": 2, "batch_size": 64, "lr": 0.28, "repeats": 5},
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
        "company_server": pub_url,
        "title": "[Laptop C Server] 4×4 Covariance Matrix Multiply (A × B)",
        "task_type": "matmul_chunk",
        "hours_needed": 0.5,
        "callback_url": f"{pub_url}/webhook/result",
        "config": {"grid_size": 2, "repeats": 10},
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


@app.get("/api/status")
def api_status():
    jobs_list = sorted(tracked_jobs.values(), key=lambda x: x["job_id"], reverse=True)
    return {
        "public_url": get_public_url(),
        "coordinator_url": CONFIG["coordinator_url"],
        "lan_ip": detect_lan_ip(),
        "port": CONFIG["port"],
        "jobs": jobs_list,
        "logs": server_logs[:50],
    }


@app.get("/", response_class=HTMLResponse)
def company_server_dashboard():
    return HTMLResponse(
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NEXUS COMPUTE | AI Company Backend Server (Laptop C)</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root { --bg:#070b14; --card:rgba(13,19,34,0.84); --alt:rgba(15,23,42,0.75); --border:rgba(30,41,59,0.92); --text:#f1f5f9; --muted:#94a3b8; --cyan:#00e5ff; --blue:#06b6d4; --green:#10b981; --amber:#f59e0b; --red:#f43f5e; --mono:"JetBrains Mono",ui-monospace,Menlo,Consolas,monospace; }
    * { box-sizing:border-box; margin:0; padding:0; }
    body {
      background-color:var(--bg);
      background-image:
        radial-gradient(circle at 15% 15%, rgba(0, 229, 255, 0.08), transparent 36%),
        radial-gradient(circle at 85% 20%, rgba(139, 92, 246, 0.09), transparent 42%),
        linear-gradient(to right, rgba(255, 255, 255, 0.022) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(255, 255, 255, 0.022) 1px, transparent 1px);
      background-size:100% 100%, 100% 100%, 48px 48px, 48px 48px;
      background-attachment:fixed;
      color:var(--text); font-family:"Inter",system-ui,sans-serif; padding:22px; max-width:1240px; margin:0 auto;
    }
    .header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px; padding:16px 20px; border:1px solid var(--border); border-radius:14px; background:rgba(7,11,20,0.85); backdrop-filter:blur(18px); margin-bottom:20px; }
    .badge { display:inline-flex; align-items:center; gap:5px; padding:3px 10px; border-radius:999px; font-size:0.73rem; font-weight:700; font-family:var(--mono); }
    .b-blue { background:rgba(0,229,255,0.14); color:#67e8f9; border:1px solid rgba(0,229,255,0.35); }
    .b-green { background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.38); }
    .b-amber { background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.38); }
    .b-red { background:rgba(244,63,94,0.16); color:#fb7185; border:1px solid rgba(244,63,94,0.4); }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-bottom:18px; }
    @media (max-width:900px) { .grid { grid-template-columns:1fr; } }
    .card { background:var(--card); backdrop-filter:blur(14px); border:1px solid var(--border); border-radius:14px; padding:18px; margin-bottom:18px; box-shadow:0 12px 32px rgba(0,0,0,0.35); }
    h2 { font-size:0.98rem; margin-bottom:12px; color:#f8fafc; }
    label { display:block; font-size:0.76rem; color:var(--muted); margin-bottom:5px; font-weight:600; }
    input, textarea, select { width:100%; background:rgba(7,11,20,0.92); color:var(--text); border:1px solid var(--border); border-radius:9px; padding:9px 11px; font-family:var(--mono); font-size:0.8rem; margin-bottom:10px; }
    input:focus, textarea:focus { outline:none; border-color:rgba(0,229,255,0.65); box-shadow:0 0 0 3px rgba(0,229,255,0.12); }
    .btn { padding:10px 16px; border:none; border-radius:10px; font-weight:700; cursor:pointer; color:#fff; font-size:0.84rem; transition:all 0.18s; }
    .btn-blue { background:linear-gradient(135deg,#06b6d4,#2563eb); box-shadow:0 6px 20px rgba(6,182,212,0.25); }
    .btn-green { background:linear-gradient(135deg,#10b981,#059669); box-shadow:0 6px 20px rgba(16,185,129,0.25); }
    .btn:hover { filter:brightness(1.1); transform:translateY(-1px); }
    .log-box { background:rgba(5,8,16,0.94); border:1px solid var(--border); border-radius:10px; padding:12px; max-height:265px; overflow-y:auto; font-family:var(--mono); font-size:0.77rem; }
    .log-row { padding:5px 0; border-bottom:1px solid rgba(30,41,59,0.45); }
    table { width:100%; border-collapse:collapse; font-size:0.83rem; }
    th, td { text-align:left; padding:9px 10px; border-bottom:1px solid rgba(30,41,59,0.75); }
    th { color:var(--muted); font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <span class="badge b-blue">LAPTOP C — STANDALONE AI COMPANY BACKEND</span>
      <h1 style="font-size:1.3rem; margin-top:6px;">NeuroCorp Production Compute Server</h1>
    </div>
    <div style="text-align:right; font-family:var(--mono); font-size:0.8rem;">
      <div>PUBLIC_URL: <strong id="pubUrl" style="color:#34d399;">detecting...</strong></div>
      <div>COORDINATOR_URL: <strong id="coordUrl" style="color:#60a5fa;">detecting...</strong></div>
    </div>
  </div>

  <div class="grid">
    <div class="card" style="margin-bottom:0;">
      <h2>Dump Calculation to Nexus Compute Coordinator (POST /submit-workload)</h2>
      <label>Workload Title</label>
      <input id="wlTitle" value="Laptop C Quant Tensor Multiply (A × B)" />
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
        <div>
          <label>Matrix A (JSON 2D array)</label>
          <textarea id="matA" rows="4">[[3,1,4,2],[0,5,2,1],[2,3,6,0],[1,4,0,5]]</textarea>
        </div>
        <div>
          <label>Matrix B (JSON 2D array)</label>
          <textarea id="matB" rows="4">[[2,0,1,3],[1,4,2,0],[0,2,5,1],[3,1,0,4]]</textarea>
        </div>
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap;">
        <button class="btn btn-green" onclick="submitMatmul()">Dump MatMul to Coordinator &rarr;</button>
        <button class="btn btn-blue" onclick="submitTraining()">Dump 8-Round MLP Training &rarr;</button>
      </div>
    </div>

    <div class="card" style="margin-bottom:0;">
      <h2>Live Lifecycle Log (Sent &rarr; Job ID &rarr; Computing &rarr; Received &rarr; Verified)</h2>
      <div class="log-box" id="logBox"></div>
    </div>
  </div>

  <div class="card">
    <h2>Submitted Workloads &amp; Local NumPy Verification Results</h2>
    <table>
      <thead>
        <tr>
          <th>Job ID</th>
          <th>Title &amp; Type</th>
          <th>Stage / Progress</th>
          <th>Retrieval Channel</th>
          <th>Local Verification</th>
          <th>Returned Output Preview</th>
        </tr>
      </thead>
      <tbody id="jobsBody"></tbody>
    </table>
  </div>

  <script>
    async function submitMatmul() {
      const payload = {
        title: document.getElementById('wlTitle').value,
        task_type: 'matmul_chunk',
        matrix_a: JSON.parse(document.getElementById('matA').value),
        matrix_b: JSON.parse(document.getElementById('matB').value),
      };
      const r = await fetch('/submit-workload', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
      });
      if (!r.ok) alert('Error: ' + await r.text());
      refresh();
    }

    async function submitTraining() {
      const payload = {
        title: 'Laptop C Data-Parallel MLP Training (8 Rounds)',
        task_type: 'gradient_step',
      };
      const r = await fetch('/submit-workload', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
      });
      if (!r.ok) alert('Error: ' + await r.text());
      refresh();
    }

    async function refresh() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        document.getElementById('pubUrl').textContent = data.public_url;
        document.getElementById('coordUrl').textContent = data.coordinator_url || '(NOT CONFIGURED)';

        document.getElementById('logBox').innerHTML = data.logs.map(l => `
          <div class="log-row">
            <span style="color:var(--muted);">${l.time}</span>
            <span class="badge ${l.stage.includes('MATCH') ? 'b-green' : (l.stage.includes('ERROR') || l.stage.includes('MISMATCH') ? 'b-red' : 'b-blue')}">${l.stage}</span>
            ${l.job_id ? `<strong>#${l.job_id}</strong> ` : ''}${l.message}
          </div>
        `).join('') || '<div style="color:var(--muted);">No workloads submitted yet. Click a button on the left!</div>';

        document.getElementById('jobsBody').innerHTML = data.jobs.map(j => {
          const ver = j.verification;
          const verHtml = ver
            ? `<span class="badge ${ver.verdict === 'MATCH' ? 'b-green' : 'b-red'}">${ver.verdict}</span><div style="font-size:0.74rem; color:var(--muted); margin-top:3px;">${ver.detail}</div>`
            : `<span class="badge b-amber">WAITING...</span>`;
          const chanHtml = (j.received_channels && j.received_channels.length)
            ? j.received_channels.map(c => `<span class="badge b-blue">${c.toUpperCase()}</span>`).join(' ')
            : `<span style="color:var(--muted);">Polling...</span>`;
          let outHtml = '<span style="color:var(--muted);">Computing on GPU Provider...</span>';
          if (j.result) {
            if (j.result.c_top_left_4x4) {
              outHtml = `<code style="color:#34d399; font-size:0.75rem;">C = ${JSON.stringify(j.result.c_top_left_4x4)}</code>`;
            } else if (j.result.final_accuracy_pct !== undefined) {
              outHtml = `<code style="color:#34d399; font-size:0.75rem;">Acc: ${j.result.final_accuracy_pct}% | Loss: ${j.result.final_loss}</code>`;
            }
          }
          return `
            <tr>
              <td style="font-family:var(--mono); font-weight:700;">#${j.job_id}</td>
              <td><strong>${j.title}</strong><br/><span class="badge b-blue">${j.task_type}</span></td>
              <td><span class="badge ${j.status === 'completed' ? 'b-green' : 'b-amber'}">${j.stage}</span><div style="font-size:0.74rem; color:var(--muted);">${j.completed_tasks}/${j.total_tasks} tasks</div></td>
              <td>${chanHtml}</td>
              <td>${verHtml}</td>
              <td>${outHtml}</td>
            </tr>
          `;
        }).join('') || '<tr><td colspan="6" style="text-align:center; color:var(--muted);">No workloads dumped yet.</td></tr>';
      } catch (e) {}
    }
    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>"""
    )


def main():
    parser = argparse.ArgumentParser(description="Standalone AI Company Backend Server (Laptop C)")
    parser.add_argument(
        "--coordinator",
        default=os.environ.get("COORDINATOR_URL", ""),
        help="Nexus Compute Coordinator URL on Laptop A (e.g. http://10.168.20.38:8080)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("COMPANY_API_KEY", "gpushare-company-live-key-2026"),
        help="Company Server API Key matching Coordinator's COMPANY_API_KEY",
    )
    parser.add_argument(
        "--public-url",
        default=os.environ.get("PUBLIC_URL", ""),
        help="Public reachable URL of THIS Company Server on Laptop C (auto-detected from LAN IP if omitted)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("COMPANY_SERVER_PORT", os.environ.get("PORT", "8080"))),
        help="Port to bind on 0.0.0.0 (default: 8080)",
    )
    args = parser.parse_args()

    CONFIG["coordinator_url"] = args.coordinator.rstrip("/")
    CONFIG["api_key"] = args.api_key
    CONFIG["port"] = args.port
    CONFIG["public_url"] = args.public_url.rstrip("/")

    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
