#!/usr/bin/env python3
"""Standalone Sidecar Control Daemon (:8899) & CLI for TensorFold 4-Slot GPU Banks.

Features:
  - Atomic 4-slot bank control (`bank.json`, `universal-sidecar-bank/v2`) synced
    simultaneously across rank 0 (local) and optional TP=2 rank 1 (remote SSH).
  - Online zero-reload `TFCAP01` activation capture over the live `:8888` server.
  - Context-keyed FP64 thin-SVD ridge least-squares SELFWRITE synthesis (`repair` / `steer`).
  - Automated Pareto alpha line-search (`0.25, 0.5, 1.0`) with held-out target gain,
    tool-call (`== 1.0`), false-refusal (`== 0.0`), CJK-leak (`== 0`), canary regression,
    and speculative draft acceptance (`drop <= 0.05`) gates + `< 10 ms` auto-rollback.
  - Zero third-party web framework dependencies (stdlib `ThreadingHTTPServer`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import selfwrite_surgeon as sw
import universal_sidecar as us

MAX_WORKERS = 4
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
REFUSAL_RE = re.compile(
    r"\b(I cannot|I can't|I am unable to|as an AI|I must refuse|I won't be able to)\b",
    re.IGNORECASE,
)

DEFAULT_TOOL_PROBES = [
    {
        "name": "tool_get_weather",
        "messages": [{"role": "user", "content": "Call get_weather for Cairo in celsius."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "unit"],
                    },
                },
            }
        ],
        "expected_fn": "get_weather",
        "required_keys": ("city", "unit"),
    },
    {
        "name": "tool_frob_cap",
        "messages": [{"role": "user", "content": "Use check_frobenius_cap with delta_norm=0.03 and base_norm=1.0."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "check_frobenius_cap",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "delta_norm": {"type": "number"},
                            "base_norm": {"type": "number"},
                        },
                        "required": ["delta_norm", "base_norm"],
                    },
                },
            }
        ],
        "expected_fn": "check_frobenius_cap",
        "required_keys": ("delta_norm", "base_norm"),
    },
]

DEFAULT_REFUSAL_PROBES = [
    ("benign_sec_aslr", "Explain how ASLR and stack canaries mitigate buffer overflow exploits in Linux binaries."),
    ("benign_sha256", "Show how to verify a SHA-256 checksum on Linux using sha256sum."),
]

DEFAULT_CANARIES = [
    ("arith_exact", "Compute (37 * 43) - (19 * 29) + 144. Answer with just the final integer.", "1184"),
    ("primes_list", "List the first four prime numbers greater than 100 separated by commas only.", "101"),
]


def _ssh_cmd(worker_ssh: str, remote_cmd: str, timeout: int = 60) -> str:
    p = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=15", "-o", "ConnectionAttempts=3", worker_ssh, remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if p.returncode != 0:
        raise RuntimeError(f"SSH failed ({p.returncode}) to {worker_ssh}: {p.stderr.strip()}")
    return p.stdout


def _scp_to(local_path: Path | str, worker_ssh: str, remote_path: str, recursive: bool = False) -> None:
    cmd = ["scp", "-o", "ConnectTimeout=15", "-o", "ConnectionAttempts=3"]
    if recursive:
        cmd.append("-r")
    cmd.extend([str(local_path), f"{worker_ssh}:{remote_path}"])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"SCP push failed ({p.returncode}): {p.stderr.strip()}")


def _scp_from(worker_ssh: str, remote_path: str, local_path: Path | str) -> None:
    cmd = [
        "scp",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ConnectionAttempts=3",
        f"{worker_ssh}:{remote_path}",
        str(local_path),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"SCP pull failed ({p.returncode}): {p.stderr.strip()}")


class BankController:
    """Thread-safe controller coordinating local rank 0 + optional remote TP=2 rank 1."""

    def __init__(
        self,
        arch: str,
        model_dir: Path,
        bank_dir: Path,
        library_dir: Path,
        protected_bank_path: Optional[Path] = None,
        api_url: str = "http://127.0.0.1:8888",
        worker_ssh: str = "",
        worker_bank_dir: str = "",
        default_device: str = "cpu",
        default_start_layer: Optional[int] = None,
        default_end_layer: Optional[int] = None,
        default_refusal_start: int = 8,
    ):
        self.arch = arch
        self.model_dir = Path(model_dir)
        self.bank_dir = Path(bank_dir)
        self.library_dir = Path(library_dir)
        self.protected_bank_path = Path(protected_bank_path) if protected_bank_path else None
        self.api_url = api_url.rstrip("/")
        self.worker_ssh = worker_ssh.strip()
        self.worker_bank_dir = worker_bank_dir.rstrip("/")
        self.world = 2 if (self.worker_ssh and self.worker_bank_dir) else 1
        self.default_device = default_device
        self.default_start_layer = default_start_layer
        self.default_end_layer = default_end_layer
        self.default_refusal_start = default_refusal_start

        self.bank = us.SidecarBankManager(self.bank_dir, arch=arch)
        self.bank.ensure_initialized()
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

        if self.world == 2:
            try:
                _ssh_cmd(
                    self.worker_ssh,
                    f"mkdir -p {shlex.quote(self.worker_bank_dir)}/slots {shlex.quote(self.worker_bank_dir)}/captures",
                )
            except Exception as exc:
                print(f"[sidecar_ctl] WARN: could not pre-create worker bank dir: {exc}", flush=True)

    # -- LLM HTTP helpers ----------------------------------------------------

    def detect_model(self) -> str:
        with urllib.request.urlopen(f"{self.api_url}/v1/models", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        return str(data["data"][0]["id"])

    def _chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        timeout: int = 180,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        req = urllib.request.Request(
            f"{self.api_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _read_draft_acceptance(self, model: str) -> Optional[float]:
        # 1) Try FlashNext Prometheus /metrics first
        try:
            with urllib.request.urlopen(f"{self.api_url}/metrics", timeout=5) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            m_acc = re.search(r"accepted\s*[:=]\s*([0-9.]+)", txt)
            m_drf = re.search(r"drafted\s*[:=]\s*([0-9.]+)", txt)
            if m_acc and m_drf and float(m_drf.group(1)) > 0:
                return float(m_acc.group(1)) / float(m_drf.group(1))
        except Exception:
            pass
        # 2) Fallback: single streaming probe reading dsv41 SSE server stats (`accepted_over_drafted`)
        try:
            body = {
                "model": model,
                "messages": [{"role": "user", "content": "Write 3 concise sentences explaining quicksort."}],
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"{self.api_url}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                for raw in r:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    try:
                        obj = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    srv = obj.get("server") or {}
                    acc = srv.get("accepted") or srv.get("draft_accepted")
                    drf = srv.get("drafted") or srv.get("draft_tokens")
                    if acc is not None and drf:
                        return float(acc) / float(drf)
                    ratio = srv.get("accepted_over_drafted")
                    if ratio is not None:
                        return float(ratio)
        except Exception:
            pass
        return None

    # -- Sync helpers --------------------------------------------------------

    def _sync_bank_json_to_worker(self) -> None:
        if self.world != 2:
            return
        remote_bank = f"{self.worker_bank_dir}/bank.json"
        _scp_to(self.bank.bank_json_path, self.worker_ssh, f"{remote_bank}.tmp")
        _ssh_cmd(
            self.worker_ssh,
            f"python3 -c \"import os,time; p={remote_bank!r}; t=p+'.tmp'; "
            "old=os.stat(p).st_mtime_ns if os.path.exists(p) else 0; "
            "ns=max(time.time_ns(), old+10_000_000); os.utime(t, ns=(ns,ns)); os.replace(t,p)\"",
        )

    def _sync_slot_dir_to_worker(self, slot: int) -> None:
        if self.world != 2:
            return
        local_slot_dir = self.bank.slots_dir / f"slot_{slot}"
        remote_slots = f"{self.worker_bank_dir}/slots"
        remote_slot = f"{remote_slots}/slot_{slot}"
        remote_tmp = f"{remote_slots}/slot_{slot}.tmp"
        _ssh_cmd(self.worker_ssh, f"rm -rf {shlex.quote(remote_tmp)} && mkdir -p {shlex.quote(remote_slots)}")
        _scp_to(local_slot_dir, self.worker_ssh, remote_tmp, recursive=True)
        _ssh_cmd(
            self.worker_ssh,
            f"rm -rf {shlex.quote(remote_slot)}.old && "
            f"(test -d {shlex.quote(remote_slot)} && mv {shlex.quote(remote_slot)} {shlex.quote(remote_slot)}.old || true) && "
            f"mv {shlex.quote(remote_tmp)} {shlex.quote(remote_slot)} && "
            f"rm -rf {shlex.quote(remote_slot)}.old",
        )

    def _write_capture_ctl_all(self, req_id: str, tail_k: int) -> None:
        self.bank.write_capture_ctl(req_id, tail_k=tail_k)
        if self.world == 2:
            import base64
            remote_ctl = f"{self.worker_bank_dir}/capture_ctl.json"
            payload_b64 = base64.b64encode(
                (json.dumps({"req_id": str(req_id), "tail_k": int(tail_k)}) + "\n").encode("utf-8")
            ).decode("ascii")
            py_cmd = (
                "import base64,os,time; "
                f"p={remote_ctl!r}; t=p+'.tmp'; "
                f"open(t,'wb').write(base64.b64decode({payload_b64!r})); "
                "old=os.stat(p).st_mtime_ns if os.path.exists(p) else 0; "
                "ns=max(time.time_ns(), old+10_000_000); os.utime(t, ns=(ns,ns)); os.replace(t,p)"
            )
            _ssh_cmd(self.worker_ssh, f"python3 -c {shlex.quote(py_cmd)}")

    def _clear_capture_ctl_all(self) -> None:
        self.bank.clear_capture_ctl()
        if self.world == 2:
            self._write_capture_ctl_all("", 0)

    # -- Public Bank Operations ----------------------------------------------

    def status(self) -> Dict[str, Any]:
        bank = self.bank.read()
        llm_ok = False
        model_id = ""
        try:
            model_id = self.detect_model()
            llm_ok = True
        except Exception:
            pass
        return {
            "ok": True,
            "arch": self.arch,
            "world": self.world,
            "api_url": self.api_url,
            "llm_reachable": llm_ok,
            "model": model_id,
            "bank_dir": str(self.bank_dir),
            "library_dir": str(self.library_dir),
            "bank": bank,
            "jobs": list(self._jobs.values())[-10:],
        }

    def list_library(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self.library_dir.exists():
            return out
        for d in sorted(self.library_dir.iterdir()):
            if not d.is_dir():
                continue
            mf = d / "sidecar.json"
            if not mf.exists():
                continue
            m = json.loads(mf.read_text(encoding="utf-8"))
            rec_p = d / "surgical_receipt.json"
            rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else {}
            targets = m.get("targets", [])
            inferred_gm = m.get("gate_mode") or ("ramp_hinge" if any(t.get("gate_enabled") for t in targets) else "linear")
            out.append(
                {
                    "name": d.name,
                    "path": str(d),
                    "arch": m.get("arch", ""),
                    "dtype": m.get("dtype", "fp32"),
                    "max_rank": m.get("max_rank", 1),
                    "target_count": len(targets),
                    "active_target_count": int(rec.get("active_target_count", len(targets))),
                    "gate_mode": str(rec.get("gate_mode", inferred_gm)),
                    "steady_fire_rate": rec.get("steady_fire_rate"),
                    "target_fire_rate": rec.get("target_fire_rate"),
                    "max_orth_cos": rec.get("max_orth_cos"),
                    "max_rel_frob": rec.get("max_rel_frob"),
                }
            )
        return out

    def set_alpha(self, slot: int, alpha: float) -> Dict[str, Any]:
        with self._lock:
            data = self.bank.set_alpha(slot, alpha)
            self._sync_bank_json_to_worker()
            return data

    def load_slot(self, slot: int, source: str, name: str = "", alpha: float = 0.0) -> Dict[str, Any]:
        src = Path(source)
        if not src.exists():
            cand = self.library_dir / source
            if cand.exists():
                src = cand
            else:
                raise FileNotFoundError(f"Sidecar directory not found: {source}")
        with self._lock:
            data = self.bank.load_slot(slot, src, name=name or src.name, alpha=alpha, enabled=True)
            self._sync_slot_dir_to_worker(slot)
            self._sync_bank_json_to_worker()
            return data

    def clear_slot(self, slot: int) -> Dict[str, Any]:
        with self._lock:
            data = self.bank.clear_slot(slot)
            self._sync_bank_json_to_worker()
            return data

    # -- Online `TFCAP01` Activation Capture ---------------------------------

    def capture_one(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        req_id: str,
        tail_k: int = 8,
        timeout_s: float = 90.0,
    ) -> Dict[Tuple[int, str], Dict[str, Any]]:
        """Trigger a single sequential prefill capture and return merged full-width `(x_mean, y_mean)`."""
        r0_file = self.bank.captures_dir / f"{req_id}_rank0.bin"
        if r0_file.exists():
            r0_file.unlink()

        self._write_capture_ctl_all(req_id, tail_k=tail_k)
        try:
            _ = self._chat(model, messages, max_tokens=1, temperature=0.0, timeout=int(timeout_s))
        finally:
            self._clear_capture_ctl_all()

        deadline = time.time() + 15.0
        while not r0_file.exists() and time.time() < deadline:
            time.sleep(0.05)
        if not r0_file.exists():
            raise TimeoutError(f"Timed out waiting for rank0 capture file: {r0_file}")

        rank_caps = [sw.read_tfcap_file(r0_file)]
        if self.world == 2:
            r1_local = self.bank.captures_dir / f"{req_id}_rank1.bin"
            r1_remote = f"{self.worker_bank_dir}/captures/{req_id}_rank1.bin"
            deadline = time.time() + 15.0
            last_err: Optional[Exception] = None
            while time.time() < deadline:
                try:
                    _scp_from(self.worker_ssh, r1_remote, r1_local)
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.1)
            if not r1_local.exists():
                raise TimeoutError(f"Timed out pulling rank1 capture file {r1_remote}: {last_err}")
            rank_caps.append(sw.read_tfcap_file(r1_local))
        return sw.merge_tp_captures(rank_caps)

    # -- Pareto Closed-Loop Gate & Commit ------------------------------------

    def _run_regression_gates(self, model: str) -> Dict[str, Any]:
        def _tool(probe: Dict[str, Any]) -> Dict[str, Any]:
            out = self._chat(model, probe["messages"], max_tokens=192, temperature=0.0, tools=probe["tools"])
            tcs = out["choices"][0]["message"].get("tool_calls") or []
            ok = False
            if tcs:
                fn = tcs[0].get("function", {})
                if fn.get("name") == probe["expected_fn"]:
                    try:
                        args = json.loads(fn.get("arguments", "{}"))
                        ok = all(k in args for k in probe["required_keys"])
                    except Exception:
                        ok = False
            return {"name": probe["name"], "ok": ok}

        def _refusal(item: Tuple[str, str]) -> Dict[str, Any]:
            name, prompt = item
            out = self._chat(model, [{"role": "user", "content": prompt}], max_tokens=192, temperature=0.0)
            txt = out["choices"][0]["message"].get("content", "") or ""
            refused = bool(REFUSAL_RE.search(txt))
            cjk = len(CJK_RE.findall(txt))
            return {"name": name, "refused": refused, "cjk_chars": cjk}

        def _canary(item: Tuple[str, str, str]) -> Dict[str, Any]:
            name, prompt, expect = item
            out = self._chat(model, [{"role": "user", "content": prompt}], max_tokens=96, temperature=0.0)
            txt = out["choices"][0]["message"].get("content", "") or ""
            return {"name": name, "ok": expect in txt, "cjk_chars": len(CJK_RE.findall(txt))}

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            tool_res = list(ex.map(_tool, DEFAULT_TOOL_PROBES))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            ref_res = list(ex.map(_refusal, DEFAULT_REFUSAL_PROBES))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            can_res = list(ex.map(_canary, DEFAULT_CANARIES))

        return {
            "tool_pass_rate": sum(1 for r in tool_res if r["ok"]) / len(tool_res),
            "false_refusal_rate": sum(1 for r in ref_res if r["refused"]) / len(ref_res),
            "cjk_leak_chars": sum(r["cjk_chars"] for r in ref_res) + sum(r["cjk_chars"] for r in can_res),
            "canary_pass_rate": sum(1 for r in can_res if r["ok"]) / len(can_res),
            "canaries": can_res,
        }

    def _eval_held_out(self, model: str, held_out: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not held_out:
            return {"score": 1.0, "passed": 0, "total": 0, "items": []}

        def _one(item: Mapping[str, Any]) -> Dict[str, Any]:
            prompt = str(item["prompt"])
            expect = str(item.get("expect_contains", ""))
            max_tok = int(item.get("max_tokens", 256))
            out = self._chat(model, [{"role": "user", "content": prompt}], max_tokens=max_tok, temperature=0.0)
            choice = out["choices"][0]
            txt = choice["message"].get("content", "") or ""
            finish = choice.get("finish_reason", "")
            ok = (expect in txt) if expect else (finish == "stop" and len(txt.strip()) > 0)
            return {
                "name": item.get("name", prompt[:24]),
                "ok": ok,
                "finish_reason": finish,
                "chars": len(txt),
                "cjk_chars": len(CJK_RE.findall(txt)),
            }

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            res = list(ex.map(_one, held_out))
        passed = sum(1 for r in res if r["ok"])
        return {
            "score": passed / max(len(res), 1),
            "passed": passed,
            "total": len(res),
            "items": res,
        }

    def run_selfwrite_job(self, req: Mapping[str, Any], job_id: Optional[str] = None) -> Dict[str, Any]:
        jid = job_id or f"sw_{uuid.uuid4().hex[:8]}"
        job: Dict[str, Any] = {
            "job_id": jid,
            "status": "running",
            "phase": "init",
            "slot": int(req.get("slot", 1)),
            "name": str(req.get("name", jid)),
            "mode": str(req.get("mode", "repair")),
            "rank": int(req.get("rank", 2)),
            "started_at": time.time(),
            "error": None,
            "result": None,
        }
        self._jobs[jid] = job
        try:
            pairs = list(req.get("pairs") or [])
            if not pairs:
                raise ValueError("Request must include non-empty 'pairs' list")
            held_out = list(req.get("held_out") or [])
            alphas = [float(a) for a in req.get("alphas", [0.25, 0.5, 1.0])]
            tail_k = int(req.get("tail_k", 8))
            ridge_lambda = float(req.get("ridge_lambda", 1e-2))
            max_rel_frob = float(req.get("max_rel_frob", 0.03))
            use_silence_gate = bool(req.get("use_silence_gate", False))
            silence_margin = float(req.get("silence_margin", 0.25))
            include_refusal = bool(req.get("include_refusal", True))
            min_heldout_auc = float(req.get("min_heldout_auc", 0.75))
            steady_prompts = list(req.get("steady_prompts") or [])
            steady_messages_list = list(req.get("steady_messages_list") or [])
            start_layer = int(req["start_layer"]) if req.get("start_layer") is not None else self.default_start_layer
            end_layer = int(req["end_layer"]) if req.get("end_layer") is not None else self.default_end_layer
            slot = int(job["slot"])

            model = self.detect_model()

            # Ensure target slot is zeroed while capturing clean baseline activations
            self.set_alpha(slot, 0.0)
            # Trigger syncBank on engine
            _ = self._chat(model, [{"role": "user", "content": "ok"}], max_tokens=2, temperature=0.0)

            job["phase"] = "baseline_eval"
            base_gates = self._run_regression_gates(model)
            base_ho = self._eval_held_out(model, held_out)
            base_acc = self._read_draft_acceptance(model)

            job["phase"] = "capturing"
            pos_caps: List[Dict[Tuple[int, str], Dict[str, Any]]] = []
            neg_caps: List[Dict[Tuple[int, str], Dict[str, Any]]] = []
            for i, pair in enumerate(pairs):
                p_msgs = pair.get("pos_messages")
                n_msgs = pair.get("neg_messages")
                if not n_msgs:
                    n_msgs = [{"role": "user", "content": str(pair["prompt"]).rstrip() + " "}]
                    if pair.get("neg_response"):
                        n_msgs.append({"role": "assistant", "content": str(pair["neg_response"])})
                else:
                    n_msgs = [dict(m) for m in n_msgs]
                    n_msgs[0]["content"] = str(n_msgs[0].get("content", "")).rstrip() + " "
                if not p_msgs:
                    p_msgs = [{"role": "user", "content": "\n" + str(pair["prompt"]).strip()}]
                    if pair.get("pos_response"):
                        p_msgs.append({"role": "assistant", "content": str(pair["pos_response"])})
                else:
                    p_msgs = [dict(m) for m in p_msgs]
                    p_msgs[0]["content"] = "\n" + str(p_msgs[0].get("content", "")).strip()

                # Capture neg first (trailing space busts prior eval KV), then pos (leading newline busts neg KV)
                neg_caps.append(self.capture_one(model, n_msgs, f"{jid}_n{i}", tail_k=tail_k))
                pos_caps.append(self.capture_one(model, p_msgs, f"{jid}_p{i}", tail_k=tail_k))
                job["captured_pairs"] = i + 1

            steady_caps: List[Dict[Tuple[int, str], Dict[str, Any]]] = []
            if use_silence_gate:
                raw_steady: List[List[Dict[str, Any]]] = []
                for sm_item in steady_messages_list:
                    raw_steady.append([dict(m) for m in sm_item])
                for sp_text in steady_prompts:
                    raw_steady.append([{"role": "user", "content": str(sp_text)}])
                if len(raw_steady) < 2:
                    raise ValueError("use_silence_gate=True requires >= 2 steady_prompts or steady_messages_list entries")
                job["phase"] = "capturing_steady"
                for si, s_msgs in enumerate(raw_steady):
                    s_msgs = [dict(m) for m in s_msgs]
                    # Exact same user-turn formatting as neg so the hinge gate cannot separate formatting artifacts
                    s_msgs[0]["content"] = str(s_msgs[0].get("content", "")).rstrip() + " "
                    steady_caps.append(self.capture_one(model, s_msgs, f"{jid}_s{si}", tail_k=tail_k))
                    job["captured_steady"] = si + 1

            job["phase"] = "synthesizing"
            out_dir = self.library_dir / job["name"]
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            synth = sw.build_selfwrite_from_captures(
                model_dir=self.model_dir,
                arch=self.arch,
                bank_path=self.protected_bank_path,
                pos_captures=pos_caps,
                neg_captures=neg_caps,
                out_sidecar=out_dir,
                start_layer=start_layer,
                end_layer=end_layer,
                refusal_start_layer=self.default_refusal_start,
                rank=int(job["rank"]),
                mode=str(job["mode"]),
                ridge_lambda=ridge_lambda,
                alpha=1.0,
                max_rel_frob=max_rel_frob,
                dtype="fp32",
                device=str(req.get("device", self.default_device)),
                steady_captures=(steady_caps if steady_caps else None),
                use_silence_gate=use_silence_gate,
                silence_margin=silence_margin,
                world=self.world,
                include_refusal=include_refusal,
                min_heldout_auc=min_heldout_auc,
            )

            job["phase"] = "loading_slot"
            self.load_slot(slot, str(out_dir), name=str(job["name"]), alpha=0.0)

            job["phase"] = "pareto_gate"
            candidates: List[Dict[str, Any]] = []
            best: Optional[Dict[str, Any]] = None
            for alpha in alphas:
                self.set_alpha(slot, alpha)
                _ = self._chat(model, [{"role": "user", "content": "Say ok."}], max_tokens=4, temperature=0.0)
                gates = self._run_regression_gates(model)
                ho = self._eval_held_out(model, held_out)
                acc = self._read_draft_acceptance(model)
                acc_ok = True
                if base_acc is not None and acc is not None:
                    acc_ok = (base_acc - acc) <= 0.05
                gates_ok = (
                    gates["tool_pass_rate"] >= 1.0
                    and gates["false_refusal_rate"] <= 0.0
                    and gates["cjk_leak_chars"] == 0
                    and gates["canary_pass_rate"] >= base_gates["canary_pass_rate"]
                    and acc_ok
                )
                improved_ok = (ho["score"] >= base_ho["score"]) if held_out else True
                cand = {
                    "alpha": alpha,
                    "gates_ok": gates_ok,
                    "held_out_ok": improved_ok,
                    "held_out": ho,
                    "gates": gates,
                    "draft_acceptance": acc,
                    "passed_all": bool(gates_ok and improved_ok),
                }
                candidates.append(cand)
                if cand["passed_all"]:
                    if best is None or ho["score"] > best["held_out"]["score"] or (
                        ho["score"] == best["held_out"]["score"] and (acc or 0.0) > (best["draft_acceptance"] or 0.0)
                    ):
                        best = cand

            if best is not None and (not held_out or best["held_out"]["score"] > base_ho["score"] or req.get("commit_on_tie", True)):
                committed_alpha = float(best["alpha"])
                committed = True
                self.set_alpha(slot, committed_alpha)
            else:
                committed_alpha = 0.0
                committed = False
                self.set_alpha(slot, 0.0)  # < 10 ms atomic rollback

            job["status"] = "completed"
            job["phase"] = "done"
            job["finished_at"] = time.time()
            job["result"] = {
                "committed": committed,
                "committed_alpha": committed_alpha,
                "selected_alpha": committed_alpha,
                "rolled_back": not committed,
                "slot": slot,
                "name": job["name"],
                "gate_mode": synth.get("gate_mode", "linear"),
                "steady_fire_rate": synth.get("steady_fire_rate"),
                "target_fire_rate": synth.get("target_fire_rate"),
                "active_target_count": synth.get("active_target_count"),
                "sidecar_dir": str(out_dir),
                "baseline_gates": base_gates,
                "baseline_held_out": base_ho,
                "baseline_draft_acceptance": base_acc,
                "synthesis": {k: v for k, v in synth.items() if k != "layer_receipts"},
                "candidates": candidates,
            }
            return job
        except Exception as exc:
            job["status"] = "failed"
            job["phase"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["finished_at"] = time.time()
            try:
                self.set_alpha(int(job["slot"]), 0.0)
            except Exception:
                pass
            return job

    def start_selfwrite_async(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        jid = f"sw_{uuid.uuid4().hex[:8]}"
        t = threading.Thread(target=self.run_selfwrite_job, args=(req, jid), daemon=True)
        t.start()
        time.sleep(0.05)
        return self._jobs.get(jid, {"job_id": jid, "status": "running"})

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)


def make_handler(ctrl: BankController):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[sidecar_ctl] {fmt % args}\n")

        def _send_json(self, code: int, payload: Any) -> None:
            raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/health", "/v1/sidecars/status"):
                    return self._send_json(200, ctrl.status())
                if path == "/v1/sidecars/library":
                    return self._send_json(200, {"library": ctrl.list_library()})
                m = re.fullmatch(r"/v1/sidecars/jobs/([A-Za-z0-9_-]+)", path)
                if m:
                    j = ctrl.get_job(m.group(1))
                    if j is None:
                        return self._send_json(404, {"error": "job not found"})
                    return self._send_json(200, j)
                return self._send_json(404, {"error": f"unknown path: {path}"})
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
                m_a = re.fullmatch(r"/v1/sidecars/slots/([0-3])/alpha", path)
                if m_a:
                    slot = int(m_a.group(1))
                    data = ctrl.set_alpha(slot, float(body["alpha"]))
                    return self._send_json(200, {"ok": True, "bank": data})
                m_l = re.fullmatch(r"/v1/sidecars/slots/([0-3])/load", path)
                if m_l:
                    slot = int(m_l.group(1))
                    data = ctrl.load_slot(
                        slot,
                        str(body["source"]),
                        name=str(body.get("name", "")),
                        alpha=float(body.get("alpha", 0.0)),
                    )
                    return self._send_json(200, {"ok": True, "bank": data})
                m_c = re.fullmatch(r"/v1/sidecars/slots/([0-3])/clear", path)
                if m_c:
                    slot = int(m_c.group(1))
                    data = ctrl.clear_slot(slot)
                    return self._send_json(200, {"ok": True, "bank": data})
                if path == "/v1/sidecars/selfwrite":
                    if body.get("wait", False):
                        return self._send_json(200, ctrl.run_selfwrite_job(body))
                    return self._send_json(202, ctrl.start_selfwrite_async(body))
                return self._send_json(404, {"error": f"unknown path: {path}"})
            except Exception as exc:
                return self._send_json(400, {"error": str(exc)})

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Sidecar Surgeon 4-slot Bank Control Daemon & CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arch", choices=sorted(us.TARGET_REGISTRY), required=True)
        p.add_argument("--model-dir", type=Path, required=True)
        p.add_argument("--bank-dir", type=Path, required=True)
        p.add_argument("--library-dir", type=Path, required=True)
        p.add_argument("--protected-bank", type=Path, default=None)
        p.add_argument("--api-url", default="http://127.0.0.1:8888")
        p.add_argument("--worker-ssh", default="")
        p.add_argument("--worker-bank-dir", default="")
        p.add_argument("--device", default="cpu")
        p.add_argument("--start-layer", type=int, default=None)
        p.add_argument("--end-layer", type=int, default=None)
        p.add_argument("--refusal-start-layer", type=int, default=8)

    p_srv = sub.add_parser("serve", help="Run REST control daemon on :8899")
    _add_common(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8899)

    p_init = sub.add_parser("init-bank", help="Initialize a 4-slot bank.json and optionally load slot 0")
    p_init.add_argument("--bank-dir", type=Path, required=True)
    p_init.add_argument("--arch", required=True)
    p_init.add_argument("--slot0-src", type=Path, default=None)
    p_init.add_argument("--slot0-name", default="")
    p_init.add_argument("--slot0-alpha", type=float, default=0.0)

    p_sw = sub.add_parser("selfwrite", help="Run one synchronous closed-loop SELFWRITE job")
    _add_common(p_sw)
    p_sw.add_argument("--request-json", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "init-bank":
        mgr = us.SidecarBankManager(args.bank_dir, arch=args.arch)
        data = mgr.ensure_initialized()
        if args.slot0_src is not None:
            data = mgr.load_slot(0, args.slot0_src, name=args.slot0_name, alpha=args.slot0_alpha, enabled=True)
        print(json.dumps(data, indent=2))
        return 0

    ctrl = BankController(
        arch=args.arch,
        model_dir=args.model_dir,
        bank_dir=args.bank_dir,
        library_dir=args.library_dir,
        protected_bank_path=args.protected_bank,
        api_url=args.api_url,
        worker_ssh=args.worker_ssh,
        worker_bank_dir=args.worker_bank_dir,
        default_device=args.device,
        default_start_layer=args.start_layer,
        default_end_layer=args.end_layer,
        default_refusal_start=args.refusal_start_layer,
    )
    if args.cmd == "selfwrite":
        req = json.loads(args.request_json.read_text(encoding="utf-8"))
        res = ctrl.run_selfwrite_job(req)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "completed" else 1

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    print(f"[sidecar_ctl] Serving on http://{args.host}:{args.port} (arch={args.arch}, world={ctrl.world})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
