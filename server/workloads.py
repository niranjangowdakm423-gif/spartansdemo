"""
Demonstration Distributed Compute Workloads & Anti-Cheat Verifier for Nexus Compute.
1. matmul_chunk: Splits a large matrix multiplication C = A @ B into 2D block tasks (row_slice of A, col_slice of B).
   Assembles the blocks and verifies against local PyTorch/NumPy matrix multiplication.
2. gradient_step: Data-parallel MLP training on a synthetic non-linear 4-class spiral/cluster dataset (or MNIST-like 64D features).
   In each round (epoch/step), the server sends the current MLP weights and a different mini-batch to each task,
   collects worker-computed gradients (via PyTorch autograd backprop), averages gradients across the round, updates weights,
   and records the live training loss and accuracy curve.
"""
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMLP(nn.Module):
    """
    Deterministic 2-layer MLP used by both the Coordinator and the Worker Agent.
    Architecture: input_dim (32) -> hidden_dim (64, ReLU) -> num_classes (4)
    """

    def __init__(self, input_dim: int = 32, hidden_dim: int = 64, num_classes: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def get_mlp_weights_dict(model: SimpleMLP) -> Dict[str, List[Any]]:
    return {
        "fc1.weight": np.round(model.fc1.weight.detach().cpu().numpy(), 6).tolist(),
        "fc1.bias": np.round(model.fc1.bias.detach().cpu().numpy(), 6).tolist(),
        "fc2.weight": np.round(model.fc2.weight.detach().cpu().numpy(), 6).tolist(),
        "fc2.bias": np.round(model.fc2.bias.detach().cpu().numpy(), 6).tolist(),
    }


def load_mlp_weights_dict(model: SimpleMLP, weights: Dict[str, Any], device: torch.device):
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor(weights["fc1.weight"], dtype=torch.float32, device=device))
        model.fc1.bias.copy_(torch.tensor(weights["fc1.bias"], dtype=torch.float32, device=device))
        model.fc2.weight.copy_(torch.tensor(weights["fc2.weight"], dtype=torch.float32, device=device))
        model.fc2.bias.copy_(torch.tensor(weights["fc2.bias"], dtype=torch.float32, device=device))


def compute_gradient_step_locally(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reference implementation of `gradient_step` used by the Coordinator to verify
    a random sample of worker tasks (anti-cheat verification).
    """
    device = torch.device("cpu")
    model = SimpleMLP()
    load_mlp_weights_dict(model, payload["weights"], device)
    model.zero_grad()

    x = torch.tensor(payload["batch_x"], dtype=torch.float32, device=device)
    y = torch.tensor(payload["batch_y"], dtype=torch.long, device=device)

    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()

    preds = logits.argmax(dim=1)
    acc = float((preds == y).float().mean().item())

    grads = {
        "fc1.weight": model.fc1.weight.grad.detach().cpu().numpy().tolist(),
        "fc1.bias": model.fc1.bias.grad.detach().cpu().numpy().tolist(),
        "fc2.weight": model.fc2.weight.grad.detach().cpu().numpy().tolist(),
        "fc2.bias": model.fc2.bias.grad.detach().cpu().numpy().tolist(),
    }
    return {
        "gradients": grads,
        "loss": float(loss.item()),
        "accuracy": acc,
        "batch_size": int(x.shape[0]),
    }


def compute_matmul_chunk_locally(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Reference implementation of `matmul_chunk` used by the Coordinator to verify
    worker results (anti-cheat verification).
    """
    a_block = torch.tensor(payload["a_block"], dtype=torch.float32)
    b_block = torch.tensor(payload["b_block"], dtype=torch.float32)
    repeats = int(payload.get("repeats", 1))
    c_block = torch.matmul(a_block, b_block)
    return {
        "c_block": c_block.numpy().tolist(),
        "row_start": payload["row_start"],
        "row_end": payload["row_end"],
        "col_start": payload["col_start"],
        "col_end": payload["col_end"],
        "repeats": repeats,
    }


def verify_worker_result(
    task_type: str, payload: Dict[str, Any], worker_result: Dict[str, Any], atol: float = 1e-2
) -> Tuple[bool, float, str]:
    """
    Recomputes the task locally (or compares against a redundant worker run) and returns:
    (is_valid, max_abs_diff, note)
    """
    if task_type == "matmul_chunk":
        ref = compute_matmul_chunk_locally(payload)
        w_arr = np.array(worker_result.get("c_block", []), dtype=np.float32)
        r_arr = np.array(ref["c_block"], dtype=np.float32)
        if w_arr.shape != r_arr.shape:
            return False, 999.0, f"Shape mismatch: got {w_arr.shape}, expected {r_arr.shape}"
        max_diff = float(np.max(np.abs(w_arr - r_arr)))
        ok = bool(np.allclose(w_arr, r_arr, atol=atol, rtol=1e-2))
        note = f"Verified matmul block (max diff={max_diff:.2e})" if ok else f"CHEAT DETECTED: diff={max_diff:.2e}"
        return ok, max_diff, note

    elif task_type == "gradient_step":
        ref = compute_gradient_step_locally(payload)
        w_grads = worker_result.get("gradients", {})
        r_grads = ref["gradients"]
        max_diff = 0.0
        for key in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
            if key not in w_grads:
                return False, 999.0, f"Missing gradient tensor '{key}'"
            wa = np.array(w_grads[key], dtype=np.float32)
            ra = np.array(r_grads[key], dtype=np.float32)
            if wa.shape != ra.shape:
                return False, 999.0, f"Gradient shape mismatch on {key}"
            diff = float(np.max(np.abs(wa - ra)))
            max_diff = max(max_diff, diff)
        ok = max_diff <= atol
        note = f"Verified gradients (max diff={max_diff:.2e})" if ok else f"CHEAT DETECTED: grad diff={max_diff:.2e}"
        return ok, max_diff, note

    return False, 999.0, f"Unknown task type {task_type}"


class MatMulJobState:
    """
    Manages a Distributed Matrix Multiplication job (C = A @ B).
    Accepts either:
    - Custom user-uploaded/entered matrices (`custom_a` and `custom_b` from CSV/JSON or formula in the Company Portal), OR
    - A formula / generator mode (`formula`: e.g. 'hilbert', 'fourier_cosine', 'polynomial', 'random_normal') or default dimensions.
    Splits A (N x K) and B (K x M) into grid_size x grid_size blocks (e.g., 4x4 = 16 tasks or 2x2 = 4 tasks for small custom matrices).
    """

    def __init__(
        self,
        job_id: int,
        matrix_size: int = 160,
        grid_size: int = 4,
        repeats: int = 10,
        custom_a: Any = None,
        custom_b: Any = None,
        formula: str = "random_normal",
    ):
        self.job_id = job_id
        self.repeats = repeats
        self.formula = formula or "random_normal"

        if custom_a is not None and custom_b is not None:
            self.A = np.array(custom_a, dtype=np.float32)
            self.B = np.array(custom_b, dtype=np.float32)
            if self.A.ndim == 1:
                self.A = self.A.reshape(1, -1)
            if self.B.ndim == 1:
                self.B = self.B.reshape(-1, 1)
            # If inner dimensions don't match, pad or align automatically so user custom inputs never crash
            k = max(self.A.shape[1], self.B.shape[0])
            if self.A.shape[1] < k:
                pad_a = np.zeros((self.A.shape[0], k), dtype=np.float32)
                pad_a[:, : self.A.shape[1]] = self.A
                self.A = pad_a
            if self.B.shape[0] < k:
                pad_b = np.zeros((k, self.B.shape[1]), dtype=np.float32)
                pad_b[: self.B.shape[0], :] = self.B
                self.B = pad_b
            self.rows_a, self.inner_k = self.A.shape
            self.cols_b = self.B.shape[1]
            self.matrix_size = self.rows_a
            self.grid_size = min(grid_size, self.rows_a, self.cols_b)
            self.grid_size = max(1, self.grid_size)
            self.input_source = f"Custom Uploaded Matrices A ({self.rows_a}×{self.inner_k}) × B ({self.inner_k}×{self.cols_b})"
        else:
            self.rows_a = matrix_size
            self.inner_k = matrix_size
            self.cols_b = matrix_size
            self.matrix_size = matrix_size
            self.grid_size = max(1, min(grid_size, matrix_size))
            rng = np.random.default_rng(seed=1000 + job_id)
            if self.formula == "hilbert":
                idx = np.arange(1, matrix_size + 1, dtype=np.float32)
                self.A = 1.0 / (idx[:, None] + idx[None, :] - 1.0)
                self.B = np.eye(matrix_size, dtype=np.float32) * 2.5 + (self.A * 0.5)
                self.input_source = f"Formula: Hilbert Matrix A[i,j] = 1/(i+j+1) ({matrix_size}×{matrix_size})"
            elif self.formula == "fourier_cosine":
                i_grid, j_grid = np.meshgrid(
                    np.linspace(0, np.pi, matrix_size), np.linspace(0, np.pi, matrix_size), indexing="ij"
                )
                self.A = np.cos(i_grid * 2.0 + j_grid).astype(np.float32)
                self.B = np.sin(i_grid - j_grid * 2.0).astype(np.float32)
                self.input_source = f"Formula: Trigonometric Wave A=cos(2i+j), B=sin(i-2j) ({matrix_size}×{matrix_size})"
            else:
                self.A = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
                self.B = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
                self.input_source = f"Gaussian Tensor Initialization ({matrix_size}×{matrix_size})"

        self.C_assembled = np.zeros((self.rows_a, self.cols_b), dtype=np.float32)
        self.C_expected = self.A @ self.B

        self.tasks: List[Dict[str, Any]] = []
        r_chunk = max(1, self.rows_a // self.grid_size)
        c_chunk = max(1, self.cols_b // self.grid_size)
        idx = 0
        for r in range(self.grid_size):
            r0 = r * r_chunk
            r1 = self.rows_a if r == self.grid_size - 1 else (r + 1) * r_chunk
            if r0 >= self.rows_a:
                continue
            for c in range(self.grid_size):
                c0 = c * c_chunk
                c1 = self.cols_b if c == self.grid_size - 1 else (c + 1) * c_chunk
                if c0 >= self.cols_b:
                    continue
                task_id = f"job{job_id}_matmul_{idx:02d}"
                payload = {
                    "row_start": r0,
                    "row_end": r1,
                    "col_start": c0,
                    "col_end": c1,
                    "repeats": repeats,
                    "a_block": np.round(self.A[r0:r1, :], 5).tolist(),
                    "b_block": np.round(self.B[:, c0:c1], 5).tolist(),
                }
                self.tasks.append(
                    {
                        "task_id": task_id,
                        "task_index": idx,
                        "task_type": "matmul_chunk",
                        "payload": payload,
                        "status": "pending",
                    }
                )
                idx += 1

        self.start_time = time.time()

    def apply_task_result(self, task_index: int, result: Dict[str, Any]):
        r0 = int(result["row_start"])
        r1 = int(result["row_end"])
        c0 = int(result["col_start"])
        c1 = int(result["col_end"])
        block = np.array(result["c_block"], dtype=np.float32)
        self.C_assembled[r0:r1, c0:c1] = block

    def finalize_summary(self) -> Dict[str, Any]:
        max_err = float(np.max(np.abs(self.C_assembled - self.C_expected)))
        frob_norm = float(np.linalg.norm(self.C_assembled))
        elapsed = round(time.time() - self.start_time, 3)
        return {
            "workload": "matmul_chunk",
            "input_source": self.input_source,
            "matrix_shape": [self.rows_a, self.cols_b],
            "grid_blocks": f"{self.grid_size}x{self.grid_size} ({len(self.tasks)} tasks)",
            "frob_norm": round(frob_norm, 4),
            "full_matrix_max_error_vs_local": float(f"{max_err:.3e}"),
            "full_matrix_verified": bool(max_err < 1e-2),
            "wall_time_seconds": elapsed,
            "a_top_left_4x4": np.round(self.A[:4, :4], 4).tolist(),
            "b_top_left_4x4": np.round(self.B[:4, :4], 4).tolist(),
            "c_top_left_4x4": np.round(self.C_assembled[:4, :4], 4).tolist(),
            "full_result_matrix_c": np.round(self.C_assembled[:32, :32], 4).tolist(),
        }


class DataParallelTrainingJobState:
    """
    Manages a Data-Parallel MLP Training job across N workers.
    - Total rounds (epochs): e.g. 12 rounds
    - Tasks per round (mini-batches per round): e.g. 2 or 4 parallel mini-batches
    - Each round dispatches `tasks_per_round` gradient_step tasks in parallel with current model weights.
    - Once all tasks in a round complete, the Coordinator averages their gradients, applies an SGD/momentum update,
      evaluates the updated model on the full dataset, and appends `{round, loss, accuracy, wall_time}` to metrics.
    """

    def __init__(
        self,
        job_id: int,
        num_rounds: int = 12,
        tasks_per_round: int = 2,
        batch_size: int = 64,
        lr: float = 0.28,
        repeats: int = 5,
        custom_samples: Any = None,
    ):
        self.job_id = job_id
        self.num_rounds = num_rounds
        self.tasks_per_round = tasks_per_round
        self.batch_size = batch_size
        self.lr = lr
        self.repeats = repeats

        torch.manual_seed(2026 + job_id)
        np.random.seed(2026 + job_id)

        self.model = SimpleMLP(input_dim=32, hidden_dim=64, num_classes=4)

        if custom_samples and isinstance(custom_samples, list) and len(custom_samples) >= 4:
            # Parse user-uploaded CSV/JSON dataset rows (last column = class label 0..3, preceding columns = features padded/trimmed to 32D)
            parsed_x = []
            parsed_y = []
            for row in custom_samples:
                if not isinstance(row, list) or len(row) < 2:
                    continue
                feats = [float(v) for v in row[:-1]]
                label = int(float(row[-1])) % 4
                if len(feats) < 32:
                    # Tile/pad features to 32D input vector
                    feats = (feats * (32 // max(1, len(feats)) + 1))[:32]
                else:
                    feats = feats[:32]
                parsed_x.append(feats)
                parsed_y.append(label)
            base_x = np.array(parsed_x, dtype=np.float32)
            base_y = np.array(parsed_y, dtype=np.int64)
            # Ensure enough samples for mini-batch sampling
            reps = max(1, (256 // len(base_x)) + 1)
            self.X = np.tile(base_x, (reps, 1))
            self.Y = np.tile(base_y, (reps,))
            self.batch_size = min(self.batch_size, len(self.X))
            self.dataset_source = f"Custom Uploaded Dataset ({len(base_x)} rows × {len(custom_samples[0])-1} features -> 32D MLP)"
        else:
            # Create a learnable synthetic 4-class dataset in 32D space
            num_samples = 1024
            centers = np.array(
                [
                    [1.5 if i % 4 == 0 else -0.5 for i in range(32)],
                    [1.5 if i % 4 == 1 else -0.5 for i in range(32)],
                    [1.5 if i % 4 == 2 else -0.5 for i in range(32)],
                    [1.5 if i % 4 == 3 else -0.5 for i in range(32)],
                ],
                dtype=np.float32,
            )
            labels = np.random.randint(0, 4, size=(num_samples,))
            noise = np.random.normal(0.0, 0.85, size=(num_samples, 32)).astype(np.float32)
            features = centers[labels] + noise
            features[:, :8] = np.sin(features[:, :8]) * 1.25

            self.X = features
            self.Y = labels
            self.dataset_source = "Synthetic 4-Class Non-Linear 32D Cluster Dataset (1,024 samples)"

        self.current_round = 0
        self.round_gradients: List[Dict[str, Any]] = []
        self.round_losses: List[float] = []
        self.round_accs: List[float] = []
        self.metrics_history: List[Dict[str, Any]] = []
        self.start_time = time.time()

        # Pre-create task shells for all rounds (num_rounds * tasks_per_round)
        self.total_tasks = num_rounds * tasks_per_round
        self.tasks: List[Dict[str, Any]] = []
        for idx in range(self.total_tasks):
            r = idx // tasks_per_round
            b = idx % tasks_per_round
            self.tasks.append(
                {
                    "task_id": f"job{job_id}_r{r:02d}_b{b:02d}",
                    "task_index": idx,
                    "round_idx": r,
                    "batch_idx": b,
                    "task_type": "gradient_step",
                    "payload": None,  # Populated dynamically when round `r` starts with latest weights
                    "status": "pending",
                }
            )

        self._prepare_current_round_payloads()

    def _prepare_current_round_payloads(self):
        if self.current_round >= self.num_rounds:
            return
        weights = get_mlp_weights_dict(self.model)
        rng = np.random.default_rng(seed=5000 + self.job_id * 100 + self.current_round)
        for b in range(self.tasks_per_round):
            idx = self.current_round * self.tasks_per_round + b
            indices = rng.choice(len(self.X), size=self.batch_size, replace=False)
            bx = np.round(self.X[indices], 5).tolist()
            by = self.Y[indices].tolist()
            self.tasks[idx]["payload"] = {
                "round": self.current_round + 1,
                "batch_index": b,
                "repeats": self.repeats,
                "weights": weights,
                "batch_x": bx,
                "batch_y": by,
            }

    def get_dispatchable_task_indices(self) -> List[int]:
        """Only tasks belonging to `self.current_round` can be dispatched in synchronous data-parallel SGD."""
        if self.current_round >= self.num_rounds:
            return []
        start = self.current_round * self.tasks_per_round
        end = start + self.tasks_per_round
        return [i for i in range(start, end) if self.tasks[i]["status"] == "pending"]

    def apply_task_result(self, task_index: int, result: Dict[str, Any]) -> bool:
        """
        Records a worker's gradients for the current round.
        Returns True if the round just finished and weights were updated.
        """
        self.round_gradients.append(result["gradients"])
        self.round_losses.append(float(result.get("loss", 0.0)))
        self.round_accs.append(float(result.get("accuracy", 0.0)))

        if len(self.round_gradients) >= self.tasks_per_round:
            # Average gradients across all workers in this round and update model weights
            with torch.no_grad():
                for name, param in [
                    ("fc1.weight", self.model.fc1.weight),
                    ("fc1.bias", self.model.fc1.bias),
                    ("fc2.weight", self.model.fc2.weight),
                    ("fc2.bias", self.model.fc2.bias),
                ]:
                    stacked = np.stack([ np.array(g[name], dtype=np.float32) for g in self.round_gradients ], axis=0)
                    avg_grad = torch.tensor(np.mean(stacked, axis=0), dtype=torch.float32)
                    param.sub_(self.lr * avg_grad)

                # Evaluate global loss & accuracy on validation sample
                vx = torch.tensor(self.X[:256], dtype=torch.float32)
                vy = torch.tensor(self.Y[:256], dtype=torch.long)
                logits = self.model(vx)
                val_loss = float(F.cross_entropy(logits, vy).item())
                val_acc = float((logits.argmax(dim=1) == vy).float().mean().item())

            metric_entry = {
                "round": self.current_round + 1,
                "batch_loss": round(float(np.mean(self.round_losses)), 4),
                "loss": round(val_loss, 4),
                "accuracy": round(val_acc * 100.0, 2),
                "elapsed_sec": round(time.time() - self.start_time, 2),
            }
            self.metrics_history.append(metric_entry)

            self.round_gradients.clear()
            self.round_losses.clear()
            self.round_accs.clear()
            self.current_round += 1
            self._prepare_current_round_payloads()
            return True
        return False

    def finalize_summary(self) -> Dict[str, Any]:
        final_loss = self.metrics_history[-1]["loss"] if self.metrics_history else None
        final_acc = self.metrics_history[-1]["accuracy"] if self.metrics_history else None
        return {
            "workload": "gradient_step (Data-Parallel MLP Training)",
            "dataset_source": getattr(self, "dataset_source", "Synthetic 32D Dataset"),
            "architecture": "32 -> 64 (ReLU) -> 4 classes",
            "rounds_completed": len(self.metrics_history),
            "tasks_per_round": self.tasks_per_round,
            "final_loss": final_loss,
            "final_accuracy_pct": final_acc,
            "wall_time_seconds": round(time.time() - self.start_time, 3),
            "loss_history": self.metrics_history,
            "trained_weights": get_mlp_weights_dict(self.model),
        }
