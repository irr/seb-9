"""Local System One server for ironbcc/Seb-9B-v2.

Exposes the clef-flash-compatible HTTP surface:

    GET  /health, /v1/models
    POST /v1/systemone, /v1/decisions

Seb-9B-v2 is not a chat model in the usual sense: each question is answered by
one forward pass over a candidate-v2 prompt with thinking disabled, then a
softmax over the logits of the option-key tokens (Y/N, wide choice keys,
0..9). No token is generated.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import (
    BASE_MODEL,
    BASE_MODEL_REVISION,
    LICENSE,
    MODEL_ID,
    MODEL_NAME,
    MODEL_REVISION,
    SYSTEM_PROMPT,
    QuestionSpec,
    build_prompt,
    build_user_content,
    encode_candidates,
    project_answer,
    validate_request,
)
from .images import (
    MAX_IMAGE_BYTES,
    build_image_prompt,
    extract_state_image,
    load_image,
)
from .model_store import resolve_model_dir

MAX_LOG_BODY = 500
RUNTIME: "Runtime | None" = None

USAGE = f"""\
{ MODEL_NAME } server

Usage:
  seb-9b-v2 [--smoke] [--debug]
  seb-9b-v2 --download-model
  seb-9b-v2 --help | --version
  python -m seb_9b_v2 [--smoke] [--debug]

Options:
  --smoke           load the model, answer one in-process request, and exit
  --debug           log requests, rendered prompts, answers, and per-question latency
  --download-model  download the pinned weights if missing, print the path, and exit
  --help            show this help and exit
  --version         show model and pinned revision and exit

Environment:
  SEB_MODEL_DIR        use this weights directory (downloaded there if incomplete)
  SEB_MODEL_ID         Hugging Face repo id (default {MODEL_ID})
  SEB_MODEL_REVISION   pinned revision (default {MODEL_REVISION})
  SEB_HOST             bind address (default 192.168.1.191)
  SEB_PORT             port (default 9000)
  SEB_DEVICE           auto, cuda (NVIDIA or AMD ROCm), mps, or cpu (default auto)
  SEB_DTYPE            auto, bfloat16, float16, or float32 (default auto)
  SEB_USE_KERNELS      1 to enable transformers/kernels hub fast kernels (default 0)
  SEB_MAX_LENGTH       maximum tokens per question prompt (default 32768)
  SEB_IMAGE_ROOT       allow local image paths only inside this directory
  SEB_IMAGE_MAX_BYTES  maximum decoded image bytes (default {MAX_IMAGE_BYTES})
  SEB_SMOKE=1          same as --smoke
  SEB_DEBUG=1          same as --debug
"""

SMOKE_BODY = {
    "model": MODEL_NAME,
    "state": "Checkout has been failing for every customer for the last hour.",
    "questions": {
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Payments or invoices",
                "technical": "Outages and errors",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How soon does this need a response?",
            "criteria": ["Can wait", "This week", "Today"],
        },
    },
}


def pick_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_rocm(torch) -> bool:
    """True when torch is a ROCm build exposing AMD GPUs through torch.cuda."""
    return bool(getattr(torch.version, "hip", None))


def pick_dtype(torch, requested: str, device: str):
    if requested != "auto":
        aliases = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        try:
            return aliases[requested]
        except KeyError:
            raise ValueError(
                f"SEB_DTYPE must be auto or one of {', '.join(sorted(aliases))}"
            ) from None
    if device.startswith("cuda"):
        # ROCm exposes the GPU as "cuda", but bf16 is not the fast path on
        # consumer RDNA parts such as Strix Halo (gfx1151); fp16 is.
        if is_rocm(torch):
            return torch.float16
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.bfloat16


def dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


def kernels_requested(requested: str, torch, device: str) -> bool:
    value = requested.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", "auto"}:
        return False
    raise ValueError("SEB_USE_KERNELS must be 1 or 0")


class FallbackWarningFilter(logging.Filter):
    """Drop the two known linear-attention fallback notices from transformers."""

    _PREFIXES = (
        "`causal_conv1d_fn` is falling back to its reference PyTorch implementation",
        "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(message.startswith(prefix) for prefix in self._PREFIXES)


def install_fallback_warning_filter() -> None:
    logger = logging.getLogger("transformers.integrations.hub_kernels")
    if not any(isinstance(f, FallbackWarningFilter) for f in logger.filters):
        logger.addFilter(FallbackWarningFilter())


class Runtime:
    """Loaded model plus the per-request decision loop."""

    def __init__(
        self,
        model_dir: Path,
        *,
        model_id: str = MODEL_ID,
        revision: str = MODEL_REVISION,
        model_name: str = MODEL_NAME,
        device_request: str = "auto",
        dtype_request: str = "auto",
        use_kernels_request: str = "0",
        max_length: int = 32768,
        debug: bool = False,
        image_root: str | None = None,
        image_max_bytes: int = MAX_IMAGE_BYTES,
    ) -> None:
        self.model_dir = model_dir
        self.model_id = model_id
        self.revision = revision
        self.model_name = model_name
        self.device_request = device_request
        self.dtype_request = dtype_request
        self.use_kernels_request = use_kernels_request
        self.max_length = max_length
        self.debug = debug
        self.image_root = image_root
        self.image_max_bytes = image_max_bytes
        self.torch = None
        self.transformers = None
        self.tokenizer = None
        self.processor = None
        self.model = None
        self.device = device_request
        self.dtype = None
        self.effective_max_length = max_length
        # The model is a 9B transformer; one GPU gains nothing from parallel
        # forwards, and the attention path is not guaranteed to be thread-safe.
        self.lock = threading.Lock()

    def load(self) -> None:
        # Keep Triton 3.9's default FP fusion and silence its transition notice.
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
        install_fallback_warning_filter()
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.transformers = transformers
        self.device = pick_device(torch, self.device_request)
        self.dtype = pick_dtype(torch, self.dtype_request, self.device)

        print(
            f"torch {torch.__version__}  transformers {transformers.__version__}", flush=True
        )
        if self.device.startswith("cuda"):
            backend = f"rocm {torch.version.hip}" if is_rocm(torch) else "cuda"
            print(
                f"device {torch.cuda.get_device_name(self.device)} ({backend})",
                flush=True,
            )
        print(
            f"loading {self.model_dir} on {self.device} ({dtype_name(self.dtype)})", flush=True
        )
        processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_dir),
            dtype=self.dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        model = model.to(self.device)
        model.eval()
        if kernels_requested(self.use_kernels_request, torch, self.device):
            # from_pretrained() kernelizes while the model is still on CPU, so
            # device-specific hub kernels (e.g. the gfx1151 one) only apply if
            # we re-run kernelization after moving to the accelerator.
            try:
                model.set_use_kernels(True)
                print("using hub kernels", flush=True)
            except Exception as exc:
                try:
                    model.reset_kernels()
                except Exception:
                    pass
                print(
                    f"hub kernels unavailable ({exc}); using reference PyTorch fallbacks",
                    flush=True,
                )
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model = model

        text_config = getattr(model.config, "text_config", model.config)
        model_max = int(getattr(text_config, "max_position_embeddings", self.max_length))
        self.effective_max_length = min(self.max_length, model_max)
        print("model ready", flush=True)

    def _probabilities(
        self, logits, key_ids: dict[str, int]
    ) -> dict[str, float]:
        torch = self.torch
        positions = torch.tensor(
            [key_ids[key] for key in key_ids], dtype=torch.long, device=self.device
        )
        weights = torch.softmax(logits.index_select(0, positions), dim=-1)
        return {
            key: float(weight)
            for key, weight in zip(key_ids, weights.tolist(), strict=True)
        }

    def option_probabilities(
        self, prompt_ids: list[int], key_ids: dict[str, int], qid: str
    ) -> tuple[dict[str, float], int]:
        """Run one text-only forward pass and softmax only the option-key logits."""
        torch = self.torch
        input_tokens = len(prompt_ids)
        if input_tokens > self.effective_max_length:
            raise ValueError(
                f"{qid}: prompt is {input_tokens} tokens; maximum is {self.effective_max_length}"
            )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids, use_cache=False, logits_to_keep=1
            ).logits[0, -1, :].float()
            probabilities = self._probabilities(logits, key_ids)
        return probabilities, input_tokens

    def image_option_probabilities(
        self, image_prompt: str, image, key_ids: dict[str, int], qid: str
    ) -> tuple[dict[str, float], int]:
        """Run one multimodal forward pass; option keys come from the text prompt."""
        torch = self.torch
        inputs = self.processor(text=[image_prompt], images=[image], return_tensors="pt")
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens > self.effective_max_length:
            raise ValueError(
                f"{qid}: prompt with image is {input_tokens} tokens; "
                f"maximum is {self.effective_max_length}"
            )
        moved = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            logits = self.model(
                **moved, use_cache=False, logits_to_keep=1
            ).logits[0, -1, :].float()
            probabilities = self._probabilities(logits, key_ids)
        return probabilities, input_tokens

    def decide(self, body: Mapping) -> dict:
        state, specs = validate_request(body)
        model_name = body.get("model", self.model_name)
        image_url, prompt_state = extract_state_image(state)
        image = None
        if image_url is not None:
            image = load_image(
                image_url, image_root=self.image_root, max_bytes=self.image_max_bytes
            )

        if self.debug:
            shown = dict(body)
            shown.setdefault("model", model_name)
            shown["state"] = prompt_state  # never print a multi-MB data URL
            print("----- DEBUG request -----", flush=True)
            print(json.dumps(shown, indent=2, ensure_ascii=False), flush=True)
            if image is not None:
                size = getattr(image, "size", None)
                dimensions = f"{size[0]}x{size[1]}" if size else "unknown size"
                print(f"----- DEBUG image loaded: {dimensions} RGB -----", flush=True)

        answers: dict[str, dict] = {}
        total_input_tokens = 0
        for qid, spec in specs.items():
            prompt = build_prompt(self.tokenizer, prompt_state, spec)
            prompt_ids, key_ids = encode_candidates(
                self.tokenizer, prompt, spec.options, qid
            )
            image_prompt = None
            if image is not None:
                user_content = build_user_content(prompt_state, spec)
                image_prompt = build_image_prompt(
                    self.processor, SYSTEM_PROMPT, user_content, image_url
                )
            if self.debug:
                label = "image prompt" if image is not None else "prompt"
                print(f"----- DEBUG {label} {qid!r} -----", flush=True)
                print(image_prompt if image is not None else prompt, flush=True)
                if self.device.startswith("cuda"):
                    self.torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                if image is None:
                    probabilities, input_tokens = self.option_probabilities(
                        prompt_ids, key_ids, qid
                    )
                else:
                    probabilities, input_tokens = self.image_option_probabilities(
                        image_prompt, image, key_ids, qid
                    )
            finally:
                if self.debug and self.device.startswith("cuda"):
                    self.torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - start) * 1000
            total_input_tokens += input_tokens
            answer = project_answer(spec, probabilities)
            answers[qid] = answer
            if self.debug:
                print(
                    f"----- DEBUG {qid!r}: {input_tokens} tokens, {latency_ms:.1f} ms -----",
                    flush=True,
                )
                print(json.dumps(answer, indent=2, ensure_ascii=False), flush=True)

        response = {
            "model": model_name,
            "answers": answers,
            "usage": {"input_tokens": total_input_tokens, "output_tokens": 0},
        }
        if self.debug:
            print("----- DEBUG response -----", flush=True)
            print(json.dumps(response, indent=2, ensure_ascii=False), flush=True)
        return response

    def health_payload(self) -> dict:
        return {
            "status": "ok",
            "model": self.model_name,
            "model_id": self.model_id,
            "revision": self.revision,
            "base_model": BASE_MODEL,
            "base_revision": BASE_MODEL_REVISION,
            "license": LICENSE,
            "device": self.device,
            "dtype": dtype_name(self.dtype),
            "max_length": self.effective_max_length,
            "images": True,
            "image_max_bytes": self.image_max_bytes,
            "torch": self.torch.__version__,
            "transformers": self.transformers.__version__,
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "model_id": self.model_id,
                    "revision": self.revision,
                }
            ],
        }

    def warmup(self) -> None:
        # Exercise the short and a longer sequence bucket before accepting traffic.
        repeats = 300 if self.device.startswith("cuda") else 8
        long_state = " ".join(
            ["Checkout latency spiked after the last deploy and retries are piling up."]
            * repeats
        )
        bodies = [SMOKE_BODY, {**SMOKE_BODY, "state": long_state}]
        start = time.perf_counter()
        for body in bodies:
            self.decide(body)
        print(f"warmed up on {len(bodies)} requests in {time.perf_counter() - start:.1f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def log_request(self, code="-", size="-") -> None:
        # Logged in _send instead, once the response body is known.
        pass

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        latency_ms = (time.perf_counter() - self._t0) * 1000
        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if len(text) > MAX_LOG_BODY:
            text = f"{text[:MAX_LOG_BODY]}…(+{len(text) - MAX_LOG_BODY} chars)"
        state = ""
        if self._state is not None:
            state = json.dumps(str(self._state), ensure_ascii=False)
            if len(state) > MAX_LOG_BODY:
                state = f"{state[:MAX_LOG_BODY]}…(+{len(state) - MAX_LOG_BODY} chars)"
            state = f" state={state}"
        self.log_message('"%s" %s %.1fms%s %s', self.requestline, status, latency_ms, state, text)

    def do_GET(self) -> None:  # noqa: N802
        self._t0 = time.perf_counter()
        self._state = None
        if self.path.split("?", 1)[0].rstrip("/") in ("/health", "/v1/models"):
            if RUNTIME is None:
                self._send(503, {"error": "model not loaded"})
            else:
                self._send(200, RUNTIME.health_payload())
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        self._t0 = time.perf_counter()
        self._state = None
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/systemone", "/v1/decisions"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if isinstance(body, dict):
                state_value = body.get("state")
                if (
                    isinstance(state_value, dict)
                    and isinstance(state_value.get("image"), dict)
                    and state_value["image"].get("type") == "image_url"
                ):
                    state_value = {**state_value, "image": "attached"}
                self._state = state_value
            if RUNTIME is None:
                raise RuntimeError("model not loaded")
            with RUNTIME.lock:
                payload = RUNTIME.decide(body)
            self._send(200, payload)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send(400, {"error": str(exc)})


def parse_cli(argv: list[str]) -> tuple[bool, bool, bool]:
    smoke = os.environ.get("SEB_SMOKE", "0") == "1"
    debug = os.environ.get("SEB_DEBUG", "0") == "1"
    download_only = False
    for arg in argv:
        if arg == "--smoke":
            smoke = True
        elif arg == "--debug":
            debug = True
        elif arg == "--download-model":
            download_only = True
        elif arg in ("-h", "--help"):
            print(USAGE, end="")
            raise SystemExit(0)
        elif arg == "--version":
            print(f"{MODEL_NAME} server")
            print(f"model: {MODEL_ID}")
            print(f"revision: {MODEL_REVISION}")
            raise SystemExit(0)
        else:
            print(f"unknown argument: {arg}\n", file=sys.stderr)
            print(USAGE, end="", file=sys.stderr)
            raise SystemExit(2)
    return smoke, debug, download_only


def main(argv: list[str] | None = None) -> int:
    global RUNTIME

    smoke, debug, download_only = parse_cli(sys.argv[1:] if argv is None else argv)
    host = os.environ.get("SEB_HOST", "192.168.1.191")
    port = int(os.environ.get("SEB_PORT", "9000"))
    max_length = int(os.environ.get("SEB_MAX_LENGTH", "32768"))
    image_root = os.environ.get("SEB_IMAGE_ROOT") or None
    image_max_bytes = int(os.environ.get("SEB_IMAGE_MAX_BYTES", str(MAX_IMAGE_BYTES)))
    model_id = os.environ.get("SEB_MODEL_ID") or MODEL_ID
    revision = os.environ.get("SEB_MODEL_REVISION") or MODEL_REVISION
    model_dir = resolve_model_dir(
        repo_root=Path.cwd(),
        model_id=model_id,
        revision=revision,
    )
    if download_only:
        print(f"model snapshot available: {model_dir}", flush=True)
        return 0

    runtime = Runtime(
        model_dir,
        model_id=model_id,
        revision=revision,
        device_request=os.environ.get("SEB_DEVICE", "auto").strip().lower() or "auto",
        dtype_request=os.environ.get("SEB_DTYPE", "auto").strip().lower() or "auto",
        use_kernels_request=os.environ.get("SEB_USE_KERNELS", "0").strip().lower()
        or "0",
        max_length=max_length,
        debug=debug,
        image_root=image_root,
        image_max_bytes=image_max_bytes,
    )
    runtime.load()
    RUNTIME = runtime

    if smoke:
        print(json.dumps(runtime.decide(SMOKE_BODY), indent=2, ensure_ascii=False), flush=True)
        return 0

    runtime.warmup()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"serving http://{host}:{port}/v1/systemone", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
