"""
Isolated Task Executor for NEXUS COMPUTE Worker Agent.
INVOKED ONLY INSIDE THE SANDBOX (either a zero-mount read-only Docker container or a restricted
subprocess with sanitized environment, empty tmpdir, and hard OS resource limits).

Security invariants enforced here:
1. Reads a single JSON task description from STDIN.
2. Strictly validates `task_type` against the hardcoded whitelist: `{"matmul_chunk", "gradient_step"}`.
3. Recursively validates that the payload contains ONLY numeric tensors / primitives (no file paths, no strings/code).
4. Executes fixed PyTorch tensor operations on CUDA GPU (if available) or CPU.
5. Writes the JSON tensor result to STDOUT and exits immediately.
"""
import json
import shutil
import subprocess
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WHITELISTED_TASKS = frozenset({"matmul_chunk", "gradient_step"})


def has_dedicated_gpu() -> bool:
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            if props.total_memory >= 1024 * 1024 * 1024:
                return True
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=8.0,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8").strip()
            lower_out = out.lower()
            if out and not any(err in lower_out for err in ("failed", "error", "no devices", "not found", "couldn't")):
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 2 and float(parts[1]) >= 1024.0:
                    return True
        except Exception:
            pass
    return False
ALLOWED_PAYLOAD_KEYS = {
    "matmul_chunk": {"row_start", "row_end", "col_start", "col_end", "repeats", "a_block", "b_block"},
    "gradient_step": {"round", "batch_index", "repeats", "weights", "batch_x", "batch_y"},
}
ALLOWED_WEIGHT_KEYS = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}


def assert_strictly_numeric_tree(obj: Any, depth: int = 0):
    """Ensures a tensor list contains ONLY int/float numbers and nested lists — zero strings, paths, or objects."""
    if depth > 5:
        raise ValueError("Tensor nesting depth exceeded security limit")
    if isinstance(obj, list):
        for item in obj:
            assert_strictly_numeric_tree(item, depth + 1)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return
    else:
        raise ValueError(f"Security violation: Non-numeric value of type {type(obj).__name__} found in tensor payload!")


def validate_payload_schema(task_type: str, payload: Dict[str, Any]):
    if task_type not in WHITELISTED_TASKS:
        raise ValueError(f"Task type '{task_type}' is NOT in the whitelist {sorted(list(WHITELISTED_TASKS))}")
    if not isinstance(payload, dict):
        raise ValueError("Task payload must be a JSON object")

    allowed_keys = ALLOWED_PAYLOAD_KEYS[task_type]
    unknown_keys = set(payload.keys()) - allowed_keys
    if unknown_keys:
        raise ValueError(f"Rejected unknown payload fields: {unknown_keys}")

    if task_type == "matmul_chunk":
        assert_strictly_numeric_tree(payload["a_block"])
        assert_strictly_numeric_tree(payload["b_block"])
    elif task_type == "gradient_step":
        weights = payload.get("weights", {})
        if not isinstance(weights, dict) or set(weights.keys()) != ALLOWED_WEIGHT_KEYS:
            raise ValueError("Invalid MLP weights dictionary keys")
        for k, v in weights.items():
            assert_strictly_numeric_tree(v)
        assert_strictly_numeric_tree(payload["batch_x"])
        assert_strictly_numeric_tree(payload["batch_y"])


class SandboxMLP(nn.Module):
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, num_classes: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def run_matmul_chunk(payload: Dict[str, Any], device: torch.device, simulate_cheat: bool = False) -> Dict[str, Any]:
    a = torch.tensor(payload["a_block"], dtype=torch.float32, device=device)
    b = torch.tensor(payload["b_block"], dtype=torch.float32, device=device)
    # On CPU-only laptops, cap inner repeats to max 5 (with gentle thread yield) so we NEVER overheat or shut down the laptop!
    raw_repeats = max(1, min(int(payload.get("repeats", 10)), 500))
    repeats = raw_repeats if device.type == "cuda" else min(raw_repeats, 5)

    c = torch.matmul(a, b)
    for _ in range(repeats - 1):
        c = torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize()
    else:
        time.sleep(0.08)

    if simulate_cheat:
        c = c + 42.0

    return {
        "c_block": np.round(c.detach().cpu().numpy(), 6).tolist(),
        "row_start": int(payload["row_start"]),
        "row_end": int(payload["row_end"]),
        "col_start": int(payload["col_start"]),
        "col_end": int(payload["col_end"]),
        "device_used": str(device),
    }


def run_gradient_step(payload: Dict[str, Any], device: torch.device, simulate_cheat: bool = False) -> Dict[str, Any]:
    model = SandboxMLP().to(device)
    weights = payload["weights"]
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor(weights["fc1.weight"], dtype=torch.float32, device=device))
        model.fc1.bias.copy_(torch.tensor(weights["fc1.bias"], dtype=torch.float32, device=device))
        model.fc2.weight.copy_(torch.tensor(weights["fc2.weight"], dtype=torch.float32, device=device))
        model.fc2.bias.copy_(torch.tensor(weights["fc2.bias"], dtype=torch.float32, device=device))

    x = torch.tensor(payload["batch_x"], dtype=torch.float32, device=device)
    y = torch.tensor(payload["batch_y"], dtype=torch.long, device=device)
    raw_repeats = max(1, min(int(payload.get("repeats", 5)), 200))
    repeats = raw_repeats if device.type == "cuda" else min(raw_repeats, 3)

    loss_val = 0.0
    acc_val = 0.0
    for _ in range(repeats):
        model.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        loss_val = float(loss.item())
        acc_val = float((logits.argmax(dim=1) == y).float().mean().item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    else:
        time.sleep(0.08)

    grads = {
        "fc1.weight": model.fc1.weight.grad.detach().cpu().numpy(),
        "fc1.bias": model.fc1.bias.grad.detach().cpu().numpy(),
        "fc2.weight": model.fc2.weight.grad.detach().cpu().numpy(),
        "fc2.bias": model.fc2.bias.grad.detach().cpu().numpy(),
    }

    if simulate_cheat:
        # Inject garbage gradients to demonstrate Anti-Cheat Verification!
        grads["fc1.weight"] = grads["fc1.weight"] + 15.0

    return {
        "gradients": {k: np.round(v, 6).tolist() for k, v in grads.items()},
        "loss": round(loss_val, 6),
        "accuracy": round(acc_val, 6),
        "batch_size": int(x.shape[0]),
        "device_used": str(device),
    }


def main():
    t0 = time.perf_counter()
    try:
        raw_input = sys.stdin.read()
        req = json.loads(raw_input)
        task_type = req.get("task_type", "")
        payload = req.get("payload", {})
        simulate_cheat = bool(req.get("simulate_cheat", False))

        validate_payload_schema(task_type, payload)

        if not has_dedicated_gpu():
            raise RuntimeError(
                "HARDWARE REJECTION: No dedicated GPU detected on this laptop! NEXUS COMPUTE strictly requires a dedicated GPU to execute compute tasks."
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Strictly limit CPU threads to 1 so a CPU-only laptop stays cool and responsive
        torch.set_num_threads(1)

        if task_type == "matmul_chunk":
            result = run_matmul_chunk(payload, device, simulate_cheat=simulate_cheat)
        elif task_type == "gradient_step":
            result = run_gradient_step(payload, device, simulate_cheat=simulate_cheat)
        else:
            raise ValueError(f"Forbidden task type: {task_type}")

        elapsed = time.perf_counter() - t0
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    "compute_seconds": round(elapsed, 4),
                    "result": result,
                    "cheated": simulate_cheat,
                }
            )
        )
        sys.stdout.flush()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "compute_seconds": round(elapsed, 4),
                    "error": str(exc),
                }
            )
        )
        sys.stdout.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
