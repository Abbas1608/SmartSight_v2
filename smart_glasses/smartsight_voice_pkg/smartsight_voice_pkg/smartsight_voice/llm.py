"""NLP layer #2 - the small LLM (optional, never in the safety path).

Backends (pick in config.yaml -> llm.backend):
  llama_cpp : llama-cpp-python, GGUF Q4_K_M, mmap'd.  SmolLM2-360M-Instruct (~230 MB) or Qwen2.5-0.5B-Instruct (~400 MB).
              (RKLLM does NOT support the RK3566 - see SmarSight_V2.pdf, software trap #1 - so the LLM runs on the A55 CPU.)
  server    : any OpenAI-compatible endpoint (llama.cpp `llama-server`, Ollama, LM Studio) - zero native deps in Python.
  none      : no LLM; everything falls back to the deterministic phrase engine.

Where the LLM is used:  (a) answering spoken questions with the live scene graph (Dexter),
                        (b) turning the scene description into one natural sentence.
Where it is NOT used:   obstacle / hazard warnings (P0/P1). At 12-18 tok/s a sentence takes ~1-2 s - far too slow
                        for "Stop, table in front". Those use phrasebook.py.
Every LLM output is validated; on any failure the caller falls back to the template text.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

from .config import resolve_path

SYSTEM_QA = (
    "You are Dexter, the voice assistant inside smart glasses worn by a blind person. "
    "Answer in at most two short spoken sentences. Use ONLY the SCENE data given. "
    "If the scene does not contain the answer, say you are not sure. "
    "Never give distances in metres or feet. Never say it is safe to walk or cross. "
    "Do not use lists, symbols or emojis."
)
SYSTEM_REWRITE = (
    "Rewrite the FACTS as one short, natural spoken sentence for a blind pedestrian. "
    "Keep every object and every direction word. Do not add objects, numbers or advice."
)

_FORBIDDEN = re.compile(r"\b(safe to (walk|cross|go)|it is safe|you can safely|\d+\s*(m|meters?|metres?|feet|ft)\b)", re.I)


class LLMUnavailable(RuntimeError):
    pass


class Backend:
    available = False

    def chat(self, system: str, user: str, max_tokens: int, timeout: float) -> Optional[str]:
        return None

    def close(self) -> None:
        pass


class NullBackend(Backend):
    available = False


class LlamaCppBackend(Backend):
    """In-process llama.cpp. Model is loaded lazily on first use and released after idle_unload_s."""

    def __init__(self, cfg: Dict[str, Any]):
        c = cfg["llm"]
        self.path = resolve_path(cfg, c["model_path"])
        if not self.path or not os.path.isfile(self.path):
            raise LLMUnavailable("GGUF model not found: %s (run scripts/download_models.sh)" % self.path)
        try:
            import llama_cpp  # noqa: F401
        except Exception as e:
            raise LLMUnavailable("llama-cpp-python not installed: %s" % e)
        self.n_ctx, self.n_threads = int(c["n_ctx"]), int(c["n_threads"])
        self.temperature = float(c["temperature"])
        self.idle_s = float(c["idle_unload_s"])
        self._llm = None
        self._lock = threading.Lock()
        self._last = time.monotonic()
        self._timer: Optional[threading.Timer] = None
        self.available = True

    def _load(self):
        if self._llm is None:
            from llama_cpp import Llama
            self._llm = Llama(model_path=self.path, n_ctx=self.n_ctx, n_threads=self.n_threads,
                              n_batch=64, use_mmap=True, use_mlock=False, verbose=False)
        return self._llm

    def chat(self, system: str, user: str, max_tokens: int, timeout: float) -> Optional[str]:
        with self._lock:
            llm = self._load()
            deadline = time.monotonic() + timeout
            kwargs: Dict[str, Any] = dict(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=max_tokens, temperature=self.temperature, top_p=0.9)
            try:
                from llama_cpp import StoppingCriteriaList
                kwargs["stopping_criteria"] = StoppingCriteriaList([lambda ids, logits: time.monotonic() > deadline])
            except Exception:
                pass
            out = llm.create_chat_completion(**kwargs)
            self._last = time.monotonic()
            self._arm_idle_timer()
            return (out["choices"][0]["message"]["content"] or "").strip()

    # -- idle unload: drop the model and tell the kernel to forget its page cache (PDF trick #3)
    def _arm_idle_timer(self) -> None:
        if self.idle_s <= 0:
            return
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(self.idle_s + 1, self._maybe_unload)
        self._timer.daemon = True
        self._timer.start()

    def _maybe_unload(self) -> None:
        with self._lock:
            if self._llm is not None and time.monotonic() - self._last >= self.idle_s:
                self._llm = None
                gc.collect()
                try:
                    fd = os.open(self.path, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except (OSError, AttributeError):
                    pass

    def close(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._llm = None


class ServerBackend(Backend):
    """OpenAI-compatible /v1/chat/completions (llama-server, Ollama, LM Studio...). stdlib only."""

    def __init__(self, cfg: Dict[str, Any]):
        c = cfg["llm"]
        self.url = c["server_url"].rstrip("/") + "/v1/chat/completions"
        self.model = c["server_model"]
        self.temperature = float(c["temperature"])
        self.available = True

    def chat(self, system: str, user: str, max_tokens: int, timeout: float) -> Optional[str]:
        body = json.dumps({"model": self.model, "temperature": self.temperature, "max_tokens": max_tokens,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
        return (data["choices"][0]["message"]["content"] or "").strip()


def make_backend(cfg: Dict[str, Any]) -> Backend:
    kind = cfg["llm"]["backend"]
    try:
        if kind == "llama_cpp":
            return LlamaCppBackend(cfg)
        if kind == "server":
            return ServerBackend(cfg)
    except LLMUnavailable as e:
        print("[smartsight.llm] LLM unavailable -> template-only mode: %s" % e, file=sys.stderr)
    return NullBackend()


# ---------------------------------------------------------------- cleaning / validation
def clean(text: str, max_words: int = 45) -> Optional[str]:
    if not text:
        return None
    t = re.sub(r"[*_`#>\[\]{}]|[\U00010000-\U0010ffff]", "", text)
    t = re.sub(r"\s+", " ", t).strip().strip('"')
    if "\n" in text and len(t.split()) > max_words:
        t = text.strip().split("\n")[0]
    words = t.split()
    if len(words) > max_words:                      # cut at the last full sentence inside the budget
        cut = " ".join(words[:max_words])
        m = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if m <= 0:
            return None
        t = cut[: m + 1]
    if not re.search(r"[.!?]$", t):                 # partial generation (timeout): keep complete sentences only
        m = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
        if m <= 0:
            return None
        t = t[: m + 1]
    if _FORBIDDEN.search(t):
        return None
    return t.strip() or None


def keeps_keywords(text: str, keywords: List[str]) -> bool:
    low = text.lower()
    return all(k.lower() in low for k in keywords if k)


class LLM:
    """Thin facade used by the assistant. All methods return None on any problem -> caller falls back."""

    def __init__(self, cfg: Dict[str, Any], backend: Optional[Backend] = None):
        self.cfg = cfg["llm"]
        self.backend = backend if backend is not None else make_backend(cfg)

    @property
    def available(self) -> bool:
        return self.backend.available

    def answer(self, question: str, scene_json: str, extra: str = "") -> Optional[str]:
        if not self.available:
            return None
        user = "SCENE: %s\n%sQUESTION: %s" % (scene_json, extra, question)
        try:
            raw = self.backend.chat(SYSTEM_QA, user, int(self.cfg["max_tokens"]), float(self.cfg["timeout_s"]))
        except Exception as e:
            print("[smartsight.llm] answer failed: %r" % e, file=sys.stderr)
            return None
        return clean(raw or "")

    def rewrite(self, facts_text: str, keywords: List[str]) -> Optional[str]:
        if not self.available or not self.cfg.get("rewrite_describe", True):
            return None
        try:
            raw = self.backend.chat(SYSTEM_REWRITE, "FACTS: " + facts_text, 50, float(self.cfg["timeout_s"]))
        except Exception as e:
            print("[smartsight.llm] rewrite failed: %r" % e, file=sys.stderr)
            return None
        out = clean(raw or "", max_words=40)
        if out and keeps_keywords(out, keywords):
            return out
        return None
