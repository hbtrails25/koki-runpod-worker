#!/usr/bin/env python3
"""KoKI RunPod Serverless vision worker.

Each request carries a short-lived KoKI job lease. The worker downloads one
image, performs barcode/OCR helpers, runs Qwen3-VL, and returns the structured
result directly to KoKI. No database credentials or permanent KoKI token enter
the container.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


WORKER_VERSION = "0.8.0"
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")
ALLOWED_HOST = os.environ.get("KOKI_ALLOWED_HOST", "koki.ntekcache.com").strip().lower()
MAX_IMAGE_BYTES = max(1, min(50, int(os.environ.get("MAX_IMAGE_MB", "25")))) * 1024 * 1024
MAX_IMAGE_EDGE = max(960, min(2560, int(os.environ.get("MAX_IMAGE_EDGE", "1600"))))
MAX_NEW_TOKENS = max(512, min(4096, int(os.environ.get("MAX_NEW_TOKENS", "2600"))))

_model: Any = None
_processor: Any = None
_model_lock = threading.Lock()


def log(message: str) -> None:
    print(f"[KoKI {WORKER_VERSION}] {message}", flush=True)


def validate_https_url(value: Any, *, expected_host: str | None = None) -> str:
    url = str(value or "").strip()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError("KoKI job URLs must use HTTPS.")
    allowed = (expected_host or ALLOWED_HOST).strip().lower()
    if allowed and host != allowed:
        raise ValueError(f"KoKI job URL host {host!r} is not allowed.")
    return url


def validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("RunPod input must be an object.")
    job_id = int(payload.get("job_id", 0))
    lease = str(payload.get("lease_token", "")).strip()
    job_type = str(payload.get("job_type", "")).strip()
    prompt = str(payload.get("prompt", "")).strip()
    if job_id < 1 or re.fullmatch(r"[a-f0-9]{64}", lease) is None:
        raise ValueError("KoKI job ID or lease is invalid.")
    if job_type not in {"card", "mixed"} or not prompt:
        raise ValueError("KoKI job type or prompt is invalid.")
    image_url = validate_https_url(payload.get("image_url"))
    host = (urlparse(image_url).hostname or "").lower()
    return {
        **payload,
        "job_id": job_id,
        "lease_token": lease,
        "job_type": job_type,
        "prompt": prompt,
        "image_url": image_url,
        "enrich_url": validate_https_url(payload.get("enrich_url"), expected_host=host),
        "complete_url": validate_https_url(payload.get("complete_url"), expected_host=host),
        "fail_url": validate_https_url(payload.get("fail_url"), expected_host=host),
        "max_items": max(1, min(30, int(payload.get("max_items", 1)))),
    }


def json_request(url: str, payload: dict[str, Any], *, timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": f"KoKI-RunPod/{WORKER_VERSION}",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            data = response.read(2 * 1024 * 1024)
    except HTTPError as error:
        detail = error.read(1000).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"KoKI callback returned HTTP {error.code}: {detail or error.reason}") from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"KoKI callback failed: {error}") from error
    try:
        result = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("KoKI callback returned unreadable JSON.") from error
    if not isinstance(result, dict) or result.get("ok") is False:
        raise RuntimeError(str(result.get("error", "KoKI rejected the callback.")) if isinstance(result, dict) else "KoKI returned an invalid response.")
    return result


def download_image(url: str) -> tuple[bytes, str]:
    request = Request(url, headers={"User-Agent": f"KoKI-RunPod/{WORKER_VERSION}"})
    try:
        with urlopen(request, timeout=180) as response:
            content_type = response.headers.get_content_type()
            data = response.read(MAX_IMAGE_BYTES + 1)
    except HTTPError as error:
        raise RuntimeError(f"KoKI image download returned HTTP {error.code}.") from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"KoKI image download failed: {error}") from error
    if len(data) > MAX_IMAGE_BYTES:
        raise RuntimeError("KoKI image exceeded the configured safety limit.")
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise RuntimeError("KoKI returned an unsupported image type.")
    return data, content_type


def prepare_image(image_bytes: bytes) -> Any:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
        return image.copy()


def scan_locally(image: Any) -> tuple[list[str], str]:
    barcodes: list[str] = []
    ocr_text = ""
    try:
        from pyzbar.pyzbar import decode as decode_barcodes

        for detected in decode_barcodes(image):
            value = re.sub(r"[^A-Za-z0-9-]", "", detected.data.decode("utf-8", errors="ignore"))
            if 6 <= len(value) <= 32 and value not in barcodes:
                barcodes.append(value)
    except Exception as error:
        log(f"Barcode helper skipped: {error}")
    try:
        import pytesseract

        ocr_text = re.sub(r"[ \t]+", " ", pytesseract.image_to_string(image, config="--psm 11")).strip()[:5000]
    except Exception as error:
        log(f"OCR helper skipped: {error}")
    return barcodes[:4], ocr_text


def fetch_enrichment(payload: dict[str, Any], barcodes: list[str], ocr_text: str) -> dict[str, Any]:
    try:
        return json_request(
            payload["enrich_url"],
            {
                "job_id": payload["job_id"],
                "lease_token": payload["lease_token"],
                "barcodes": barcodes,
                "ocr_text": ocr_text,
            },
            timeout=150,
        )
    except Exception as error:
        log(f"Free-source enrichment skipped: {error}")
        return {}


def build_prompt(base_prompt: str, barcodes: list[str], ocr_text: str, enrichment: dict[str, Any]) -> str:
    context: dict[str, Any] = {}
    if barcodes:
        context["locally_detected_barcodes"] = barcodes
    if ocr_text:
        context["local_ocr_text"] = ocr_text
    if isinstance(enrichment.get("lookups"), list) and enrichment["lookups"]:
        context["licensed_or_free_catalog_matches"] = enrichment["lookups"]
    if isinstance(enrichment.get("verified_examples"), list) and enrichment["verified_examples"]:
        context["owner_verified_memory"] = enrichment["verified_examples"]
    if not context:
        return base_prompt
    return (
        base_prompt
        + "\n\nSupporting context follows. Use it only when it agrees with visible evidence. "
        + "Never copy an identity from memory when the photograph does not match.\n"
        + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    )


def get_model() -> tuple[Any, Any]:
    global _model, _processor
    if _model is not None and _processor is not None:
        return _model, _processor
    with _model_lock:
        if _model is not None and _processor is not None:
            return _model, _processor
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        log(f"Loading {MODEL_ID}")
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            torch_dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        _model.eval()
        log(f"Loaded {MODEL_ID}")
        return _model, _processor


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start < 0:
            raise RuntimeError("The vision model returned no JSON object.")
        try:
            parsed, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except json.JSONDecodeError as error:
            raise RuntimeError("The vision model returned unreadable JSON.") from error
    if not isinstance(parsed, dict):
        raise RuntimeError("The vision model returned an invalid result.")
    return parsed


def normalize_result(result: dict[str, Any], job_type: str, max_items: int) -> dict[str, Any]:
    if job_type == "card":
        result["confidence"] = max(0.0, min(1.0, float(result.get("confidence", 0) or 0)))
        result["needs_back_photo"] = bool(result.get("needs_back_photo", True))
        return result
    items = result.get("items")
    if not isinstance(items, list):
        raise RuntimeError("The vision model did not return a product list.")
    normalized: list[dict[str, Any]] = []
    for item in items[:max_items]:
        if not isinstance(item, dict):
            continue
        item["confidence"] = max(0.0, min(1.0, float(item.get("confidence", 0) or 0)))
        item["quantity"] = max(1, min(999, int(item.get("quantity", 1) or 1)))
        item["needs_review"] = bool(item.get("needs_review", False)) or not item.get("product_name")
        bbox = item.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(value, (int, float)) for value in bbox)):
            item["bbox"] = None
        else:
            item["bbox"] = [max(0.0, min(1.0, float(value))) for value in bbox]
        normalized.append(item)
    if not normalized:
        raise RuntimeError("The vision model returned no usable products.")
    return {**result, "items": normalized}


def analyze(image: Any, prompt: str, job_type: str, max_items: int) -> dict[str, Any]:
    import torch

    model, processor = get_model()
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_length = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS if job_type == "mixed" else min(1400, MAX_NEW_TOKENS),
            do_sample=False,
            use_cache=True,
        )
    answer = processor.batch_decode(output[:, input_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return normalize_result(parse_json_object(answer), job_type, max_items)


def report_failure(payload: dict[str, Any], message: str) -> None:
    try:
        json_request(
            payload["fail_url"],
            {"job_id": payload["job_id"], "lease_token": payload["lease_token"], "error": message[:500]},
            timeout=60,
        )
    except Exception as error:
        log(f"Could not report failure to KoKI: {error}")


def handler(job: dict[str, Any]) -> dict[str, Any]:
    raw = job.get("input", {}) if isinstance(job, dict) else {}
    if isinstance(raw, dict) and raw.get("action") == "health":
        return {
            "ok": True,
            "worker_version": WORKER_VERSION,
            "model": MODEL_ID,
            "capabilities": ["qwen3_vl", "tesseract_ocr", "zbar_barcode", "structured_json", "koki_callbacks"],
        }
    started = time.monotonic()
    payload: dict[str, Any] | None = None
    try:
        payload = validate_payload(raw)
        image_bytes, _content_type = download_image(payload["image_url"])
        image = prepare_image(image_bytes)
        barcodes, ocr_text = scan_locally(image)
        enrichment = fetch_enrichment(payload, barcodes, ocr_text)
        prompt = build_prompt(payload["prompt"], barcodes, ocr_text, enrichment)
        result = analyze(image, prompt, payload["job_type"], payload["max_items"])
        execution_ms = int((time.monotonic() - started) * 1000)
        result["_koki"] = {
            "worker_version": WORKER_VERSION,
            "processor": "runpod",
            "model": MODEL_ID,
            "local_barcodes": barcodes,
            "ocr_preview": ocr_text[:1000],
            "free_lookup_count": len(enrichment.get("lookups", [])) if isinstance(enrichment.get("lookups"), list) else 0,
            "execution_ms": execution_ms,
        }
        callback = json_request(
            payload["complete_url"],
            {"job_id": payload["job_id"], "lease_token": payload["lease_token"], "result": result},
            timeout=240,
        )
        return {"ok": True, "job_id": payload["job_id"], "execution_ms": execution_ms, "koki_status": callback.get("result", {})}
    except Exception as error:
        message = str(error) or error.__class__.__name__
        log(f"Job failed: {message}")
        if payload is not None:
            report_failure(payload, message)
        return {"ok": False, "error": message[:500]}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
