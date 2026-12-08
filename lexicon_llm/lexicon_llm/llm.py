"""Gọi mô hình OpenAI, nhận câu trả lời JSON đúng schema.

Mọi câu trả lời được lưu vào một file đệm (.jsonl), khoá là sha256 của (mô hình, temperature, tên, prompt, câu hỏi,
schema): chạy lại không tốn tiền và ra đúng kết quả cũ. Khoá API lấy từ biến môi trường OPENAI_API_KEY.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# USD / 1 triệu token: vào, vào đã được OpenAI đệm, ra. Giá đọc trên developers.openai.com ngày 2026-11-26.
PRICES = {"gpt-4o-mini": (0.15, 0.075, 0.60)}
MAX_STREAK = 20  # chừng này yêu cầu lỗi liên tiếp thì coi là lỗi chung (mất mạng...) và dừng


class LLMError(RuntimeError):
    """Lỗi của một yêu cầu: bỏ caption đó, chạy lại sau."""


class LLMCut(LLMError):
    """Câu trả lời bị cắt vì hết token (GPT-4o mini đôi khi in khoảng trắng mãi không dừng)."""


class LLMFatal(LLMError):
    """Lỗi làm mọi yêu cầu sau cũng hỏng (sai khoá, hết tiền, mô hình đã bị tắt): dừng ngay."""


def price(model: str):
    """Giá (vào, vào đã đệm, ra) của mô hình, hoặc None nếu không biết."""
    return next((p for name, p in PRICES.items() if model.startswith(name)), None)


def _api_error(ex: Exception) -> LLMError:
    """Lỗi của thư viện OpenAI -> LLMFatal (sai khoá, hết tiền, không có mô hình) hoặc LLMError (lỗi lẻ tẻ)."""
    name = type(ex).__name__
    fatal = (
        name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError")
        or str(getattr(ex, "code", "") or "") == "insufficient_quota"
    )
    msg = f"{name}: {str(ex)[:300]}"
    if fatal:
        return LLMFatal(msg)
    return LLMError(msg)


class LLM:
    def __init__(self, model: str, cache_path, temperature: float | None = 0.0, max_output_tokens: int = 2000, client=None):
        """temperature=None: không gửi tham số này (cho mô hình không nhận nó). client: thay client OpenAI (để test)."""
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._client = client
        self._lock = threading.Lock()
        self.calls = 0
        self.usage = {"input": 0, "cached": 0, "output": 0}  # chỉ đếm lần gọi thật trong phiên này
        self._cache, self._newline = self._read_cache()

    def _read_cache(self) -> tuple[dict, bool]:
        """Đọc file đệm. Dòng hỏng (máy tắt giữa lúc ghi) thì bỏ qua; khi đó lần ghi sau phải xuống dòng trước."""
        raw = self.cache_path.read_bytes() if self.cache_path.exists() else b""
        cache = {}
        for line in raw.split(b"\n"):
            try:
                o = json.loads(line.decode("utf-8"))
                cache[o["key"]] = o["output"]
            except (ValueError, KeyError, TypeError):
                continue
        needs_newline = bool(raw) and not raw.endswith(b"\n")
        return cache, needs_newline

    @property
    def client(self):
        """Client OpenAI, tạo khi cần lần đầu."""
        with self._lock:
            if self._client is None:
                try:
                    from openai import OpenAI, OpenAIError
                except ImportError as ex:
                    raise LLMFatal("Chưa cài thư viện OpenAI: pip install openai") from ex
                try:
                    self._client = OpenAI(max_retries=6, timeout=90)
                except OpenAIError as ex:
                    raise LLMFatal("Chưa có khoá API: đặt biến môi trường OPENAI_API_KEY") from ex
        return self._client

    def _key(self, *parts) -> str:
        raw = json.dumps([self.model, self.temperature, *parts], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def cached(self, name: str, system: str, user: str, schema: dict) -> bool:
        """Câu hỏi này đã có trong bộ đệm chưa."""
        return self._key(name, system, user, schema) in self._cache

    def ask(self, name: str, system: str, user: str, schema: dict) -> dict:
        """Hỏi mô hình (hoặc lấy từ bộ đệm); trả dict đúng schema. Lỗi thì ném LLMError (bị cắt: LLMCut)."""
        key = self._key(name, system, user, schema)
        if key in self._cache:
            return self._cache[key]
        r, tokens = self._request(name, system, user, schema)
        out = self._read_answer(name, r)
        row = {
            "key": key,
            "name": name,
            "model": r.model,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "usage": tokens,
            "output": out,
        }
        return self._save(key, row)

    def _request(self, name, system, user, schema):
        """Gửi một yêu cầu; cộng số token vào self.usage (câu trả lời hỏng vẫn bị tính tiền)."""
        client = self.client
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        try:
            r = client.responses.create(
                model=self.model,
                instructions=system,
                input=user,
                max_output_tokens=self.max_output_tokens,
                store=False,  # không để OpenAI lưu caption
                text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
                **extra,
            )
        except Exception as ex:  # lỗi của thư viện OpenAI, sau khi nó đã tự thử lại max_retries lần
            raise _api_error(ex) from ex

        tokens = [0, 0, 0]
        if r.usage:
            details = getattr(r.usage, "input_tokens_details", None)
            tokens = [r.usage.input_tokens, getattr(details, "cached_tokens", 0) or 0, r.usage.output_tokens]
        with self._lock:
            self.calls += 1
            for k, n in zip(("input", "cached", "output"), tokens):
                self.usage[k] += n
        return r, tokens

    @staticmethod
    def _read_answer(name: str, r) -> dict:
        """Lấy JSON từ câu trả lời; câu trả lời bị cắt, bị từ chối, hay không phải JSON thì ném lỗi."""
        if r.status != "completed":
            msg = f"{name}: trạng thái {r.status} ({getattr(r, 'incomplete_details', None)})"
            if r.status == "incomplete":
                raise LLMCut(msg)
            raise LLMError(msg)
        for item in r.output:
            for part in getattr(item, "content", None) or []:
                if part.type == "refusal":
                    raise LLMError(f"{name}: mô hình từ chối: {part.refusal}")
        try:
            return json.loads(r.output_text)
        except json.JSONDecodeError as ex:
            raise LLMError(f"{name}: trả lời không phải JSON") from ex

    def _save(self, key: str, row: dict) -> dict:
        """Thêm câu trả lời vào bộ đệm và file đệm. Hai luồng hỏi cùng một câu thì giữ câu trả lời đến trước."""
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            self._cache[key] = row["output"]
            with open(self.cache_path, "a", encoding="utf-8", newline="\n") as f:
                prefix = "\n" if self._newline else ""
                f.write(prefix + json.dumps(row, ensure_ascii=False) + "\n")
            self._newline = False
        return row["output"]

    def map(self, fn, items, workers: int, label: str = ""):
        """Chạy fn trên từng phần tử, song song `workers` luồng; kết quả theo đúng thứ tự.
        Phần tử lỗi cho ra chính LLMError đó; gặp LLMFatal hoặc MAX_STREAK lỗi liên tiếp thì dừng cả loạt."""
        items = list(items)
        out = [None] * len(items)
        done = 0
        streak = 0
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        try:
            futs = {pool.submit(fn, x): i for i, x in enumerate(items)}
            for fut in as_completed(futs):
                try:
                    out[futs[fut]] = fut.result()
                    streak = 0
                except LLMFatal:
                    raise
                except LLMError as ex:
                    out[futs[fut]] = ex
                    streak += 1
                    if streak >= MAX_STREAK:
                        raise LLMFatal(f"{MAX_STREAK} yêu cầu liên tiếp đều lỗi, dừng lại: {ex}") from ex
                done += 1
                if label and (done % 500 == 0 or done == len(items)):
                    print(f"  {label}: {done}/{len(items)} | gọi thật {self.calls} | {self.cost_text()}", flush=True)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return out

    def cost(self) -> float | None:
        """Tiền (USD) của các lần gọi thật trong phiên này; None nếu không biết giá mô hình."""
        p = price(self.model)
        if p is None:
            return None
        u = self.usage
        total = ((u["input"] - u["cached"]) * p[0] + u["cached"] * p[1] + u["output"] * p[2]) / 1e6
        return round(total, 4)

    def cost_text(self) -> str:
        c = self.cost()
        if c is None:
            return "không rõ giá của mô hình này"
        return f"{c:.3f} USD"
