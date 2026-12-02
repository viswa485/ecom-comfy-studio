"""Async ComfyUI REST + WebSocket API client with deterministic mock execution."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import mimetypes
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import websockets
from PIL import Image, ImageEnhance

from ecom_comfy.models import (
    LIGHTING_PRESETS,
    LightingPresetConfig,
    LightingPresetName,
    WorkflowExecutionResult,
)

logger = logging.getLogger(__name__)


class ComfyClientError(RuntimeError):
    """Base error raised by the ComfyUI client."""


class ComfyExecutionError(ComfyClientError):
    """Raised when ComfyUI reports an execution error over WebSocket."""


class ComfyTimeoutError(ComfyClientError):
    """Raised when a ComfyUI execution exceeds the configured timeout."""


def compute_workflow_hash(workflow: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash for a ComfyUI API-format workflow dict."""
    canonical = json.dumps(workflow, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_workflow_dag(data: dict[str, Any], workflow_path: Path) -> None:
    """Verify node schemas, link targets, and acyclicity for a ComfyUI API graph."""
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in data}

    for node_id, node in data.items():
        if not isinstance(node, dict) or "class_type" not in node or "inputs" not in node:
            raise ComfyClientError(
                f"Node '{node_id}' in {workflow_path} is missing 'class_type' or 'inputs'"
            )
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not class_type.strip():
            raise ComfyClientError(
                f"Node '{node_id}' in {workflow_path} has an invalid 'class_type'"
            )
        if not isinstance(inputs, dict):
            raise ComfyClientError(f"Node '{node_id}' in {workflow_path} must have a dict 'inputs'")
        for input_name, value in inputs.items():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], int)
            ):
                target_id = value[0]
                if target_id not in data:
                    raise ComfyClientError(
                        f"Node '{node_id}' input '{input_name}' in {workflow_path} "
                        f"references missing node '{target_id}'"
                    )
                if target_id == node_id:
                    raise ComfyClientError(
                        f"Node '{node_id}' input '{input_name}' in {workflow_path} "
                        "contains a self-reference"
                    )
                adjacency[node_id].append(target_id)

    # Detect cycles in dependency graph (0 = unvisited, 1 = visiting, 2 = visited)
    state: dict[str, int] = {}

    def _visit(nid: str) -> None:
        node_state = state.get(nid, 0)
        if node_state == 1:
            raise ComfyClientError(
                f"Workflow graph in {workflow_path} contains a cycle involving node '{nid}'"
            )
        if node_state == 2:
            return
        state[nid] = 1
        for dep in adjacency[nid]:
            _visit(dep)
        state[nid] = 2

    for nid in data:
        if state.get(nid, 0) == 0:
            _visit(nid)


def load_workflow(workflow_path: Path) -> dict[str, Any]:
    """Load and validate a ComfyUI API-format workflow JSON file."""
    if not workflow_path.exists():
        raise FileNotFoundError(f"Workflow template not found: {workflow_path}")

    try:
        with workflow_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ComfyClientError(
            f"Malformed JSON in ComfyUI workflow {workflow_path}: {exc}"
        ) from exc

    if not isinstance(data, dict) or not data:
        raise ComfyClientError(f"Invalid ComfyUI API workflow JSON in {workflow_path}")

    _validate_workflow_dag(data, workflow_path)
    return data


def _resolve_lighting_preset(
    lighting_preset: LightingPresetName | str,
) -> LightingPresetConfig:
    """Normalize string or enum lighting preset into its configuration object."""
    try:
        preset_enum = LightingPresetName(lighting_preset)
    except ValueError as exc:
        valid = ", ".join(p.value for p in LightingPresetName)
        msg = f"Unknown lighting preset '{lighting_preset}'. Choose from: {valid}"
        raise ValueError(msg) from exc
    return LIGHTING_PRESETS[preset_enum]


def _render_prompt_text(
    template_text: str,
    prompt: str,
    lighting_cfg: LightingPresetConfig,
) -> str:
    """Render parameterized prompt templates or build a combined fashion prompt."""
    if "{{CAMPAIGN_BRIEF}}" in template_text or "{{LIGHTING_PROMPT}}" in template_text:
        rendered = template_text.replace("{{CAMPAIGN_BRIEF}}", prompt)
        rendered = rendered.replace("{{LIGHTING_PROMPT}}", lighting_cfg.prompt_modifier)
        return rendered
    return f"{prompt}, {lighting_cfg.prompt_modifier}"


def patch_workflow(
    workflow: dict[str, Any],
    *,
    input_image_name: str,
    prompt: str,
    seed: int,
    lighting_preset: LightingPresetName | str = LightingPresetName.STUDIO_SOFTBOX,
    filename_prefix: str | None = None,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    """Return a deep-copied workflow with parameterized nodes patched.

    Parameter discovery uses ``_meta.ecom_param`` when present, falling back to
    standard ComfyUI ``class_type`` and ``_meta.title`` conventions so generic
    API-format workflows also work cleanly.
    """
    lighting_cfg = _resolve_lighting_preset(lighting_preset)
    patched = copy.deepcopy(workflow)

    for node in patched.values():
        meta = node.get("_meta", {})
        param_tag = meta.get("ecom_param")
        title = str(meta.get("title", "")).lower()
        class_type = str(node.get("class_type", ""))
        inputs = node.get("inputs", {})

        # 1. Input image node
        if param_tag == "input_image" and "image" in inputs:
            inputs["image"] = input_image_name

        # 2. Brand prompt node (ComfyUI custom node supplied by this repository)
        if (
            param_tag == "brand_prompt" or class_type == "EcomBrandPrompt"
        ) and "campaign_brief" in inputs:
            inputs["campaign_brief"] = _render_prompt_text(
                str(inputs["campaign_brief"]), prompt, lighting_cfg
            )

        # 3. Positive prompt node. A linked input must remain a ComfyUI link;
        # the upstream EcomBrandPrompt node owns the dynamic prompt in that case.
        if param_tag == "prompt" or (
            param_tag is None
            and class_type == "CLIPTextEncode"
            and "negative" not in title
            and "guardrail" not in title
        ):
            target_key = "text" if "text" in inputs else "prompt" if "prompt" in inputs else None
            if target_key is not None:
                value = inputs[target_key]
                is_link = (
                    isinstance(value, list)
                    and len(value) == 2
                    and isinstance(value[0], str)
                    and value[0] in patched
                )
                if not is_link:
                    inputs[target_key] = _render_prompt_text(str(value), prompt, lighting_cfg)

        # 3. Optional negative prompt override
        if (
            negative_prompt is not None
            and (
                param_tag == "negative_prompt"
                or (param_tag is None and class_type == "CLIPTextEncode" and "negative" in title)
            )
            and "text" in inputs
        ):
            inputs["text"] = negative_prompt

        # 4. Deterministic seed patching on samplers / noise generators
        if param_tag == "seed" or (
            param_tag is None
            and class_type in {"KSampler", "KSamplerAdvanced", "SamplerCustom", "RandomNoise"}
        ):
            if "seed" in inputs:
                inputs["seed"] = int(seed)
            if "noise_seed" in inputs:
                inputs["noise_seed"] = int(seed)

        # 5. Lighting / relighting preset node
        if param_tag == "lighting_preset" or (
            param_tag is None and ("relight" in title or "iclight" in class_type.lower())
        ):
            if "lighting_preset" in inputs:
                inputs["lighting_preset"] = lighting_cfg.name.value
            if "color_temperature_k" in inputs:
                inputs["color_temperature_k"] = lighting_cfg.color_temperature_k
            if "intensity" in inputs:
                inputs["intensity"] = lighting_cfg.intensity
            if "light_direction" in inputs:
                inputs["light_direction"] = lighting_cfg.light_direction
            if "text" in inputs:
                inputs["text"] = _render_prompt_text(str(inputs["text"]), prompt, lighting_cfg)

        # 6. Output filename prefix
        if (
            filename_prefix
            and (
                param_tag == "output_asset"
                or class_type in {"SaveImage", "VHS_VideoCombine", "SaveAnimatedWEBP"}
            )
            and "filename_prefix" in inputs
        ):
            inputs["filename_prefix"] = filename_prefix

    return patched


def _workflow_produces_video(workflow: dict[str, Any], workflow_name: str) -> bool:
    """Detect whether a workflow emits a motion/video artifact rather than a still image."""
    if "motion" in workflow_name.lower() or "video" in workflow_name.lower():
        return True
    for node in workflow.values():
        if node.get("class_type") in {"VHS_VideoCombine", "SaveAnimatedWEBP", "SaveWEBM"}:
            return True
    return False


class ComfyClient:
    """Async ComfyUI REST + WebSocket client with deterministic ``--mock`` support."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        *,
        mock: bool = False,
        timeout: float = 120.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.5,
        client_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.mock = mock
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.client_id = client_id or uuid.uuid4().hex
        self._http: httpx.AsyncClient | None = http_client
        self._owns_http = http_client is None
        self._object_info_cache: set[str] | None = None
        self._object_info_lock = asyncio.Lock()

    async def __aenter__(self) -> ComfyClient:
        if not self.mock and self._http is None:
            self._http = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._http

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        retryable: bool | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Retry transient failures only when repeating the request is safe.

        Read-only HTTP methods are retryable by default. Callers may explicitly
        opt an operation in when it is idempotent by contract (for example an
        overwrite-enabled image upload). Generation submission is intentionally
        not retried because a lost response can otherwise enqueue duplicate work.
        """
        client = self._get_http()
        can_retry = method.upper() in {"GET", "HEAD", "OPTIONS"} if retryable is None else retryable
        max_attempts = self.max_retries if can_retry else 1
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = await client.request(method, url, **kwargs)
                if response.status_code >= 500 and can_retry and attempt < max_attempts:
                    logger.warning(
                        "ComfyUI %s %s returned %s (attempt %d/%d)",
                        method,
                        url,
                        response.status_code,
                        attempt,
                        max_attempts,
                    )
                    await asyncio.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))
                    continue
                response.raise_for_status()
                return response
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= max_attempts:
                    break
                logger.warning(
                    "Transient transport error on %s %s (attempt %d/%d): %s",
                    method,
                    url,
                    attempt,
                    max_attempts,
                    exc,
                )
                await asyncio.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))

        raise ComfyClientError(
            f"ComfyUI request {method} {url} failed after {max_attempts} attempt(s)"
        ) from last_exc

    async def health_check(self) -> dict[str, Any]:
        """Query ComfyUI ``/system_stats`` to verify server availability."""
        if self.mock:
            return {"system": {"comfyui_version": "mock"}, "devices": []}
        resp = await self._request_with_retry("GET", "/system_stats")
        return dict(resp.json())

    async def validate_workflow_nodes(self, workflow: dict[str, Any]) -> set[str]:
        """Check that every workflow node class is registered by the target ComfyUI."""
        if self.mock:
            return {
                str(node.get("class_type"))
                for node in workflow.values()
                if isinstance(node, dict) and node.get("class_type")
            }
        async with self._object_info_lock:
            if self._object_info_cache is None:
                response = await self._request_with_retry("GET", "/object_info")
                object_info = response.json()
                if not isinstance(object_info, dict):
                    raise ComfyClientError("ComfyUI /object_info returned an invalid payload")
                self._object_info_cache = set(object_info)

        required = {
            str(node.get("class_type"))
            for node in workflow.values()
            if isinstance(node, dict) and node.get("class_type")
        }
        missing = sorted(required - self._object_info_cache)
        if missing:
            raise ComfyClientError(
                "ComfyUI is missing required workflow node class(es): " + ", ".join(missing)
            )
        return required

    async def interrupt(self) -> None:
        """Request interruption of the currently executing prompt on ComfyUI."""
        if self.mock:
            return
        await self._request_with_retry("POST", "/interrupt")

    def _ws_url(self, client_id: str | None = None) -> str:
        """Build a WebSocket URL for one execution-specific ComfyUI client identity."""
        parsed = urlparse(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        session_id = client_id or self.client_id
        return f"{ws_scheme}://{parsed.netloc}/ws?clientId={session_id}"

    async def upload_image(
        self,
        image_path: Path,
        *,
        remote_name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        """Upload an image under an execution-unique remote name by default."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Input studio image not found: {image_path}")

        upload_name = remote_name or image_path.name
        if Path(upload_name).name != upload_name or upload_name in {"", ".", ".."}:
            raise ComfyClientError(f"Unsafe ComfyUI input filename: {upload_name!r}")

        if self.mock:
            return upload_name

        content_type = mimetypes.guess_type(upload_name)[0] or "application/octet-stream"
        files = {"image": (upload_name, image_path.read_bytes(), content_type)}
        data = {"overwrite": "true" if overwrite else "false"}
        resp = await self._request_with_retry(
            "POST",
            "/upload/image",
            retryable=overwrite,
            files=files,
            data=data,
        )
        payload = resp.json()

        name = payload.get("name", upload_name)
        subfolder = payload.get("subfolder", "")
        return f"{subfolder}/{name}" if subfolder else str(name)

    async def queue_prompt(
        self,
        workflow: dict[str, Any],
        *,
        client_id: str | None = None,
    ) -> str:
        """Submit a workflow, scoped to the WebSocket identity for this execution."""
        resp = await self._request_with_retry(
            "POST",
            "/prompt",
            json={"prompt": workflow, "client_id": client_id or self.client_id},
        )
        payload = resp.json()
        if "prompt_id" not in payload:
            raise ComfyClientError(f"ComfyUI /prompt response missing prompt_id: {payload}")
        return str(payload["prompt_id"])

    async def _history_completed(self, prompt_id: str) -> bool:
        """Return whether ComfyUI history confirms a prompt has finished."""
        try:
            resp = await self._request_with_retry("GET", f"/history/{prompt_id}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return False
            raise
        history = resp.json()
        entry = history.get(prompt_id)
        if not isinstance(entry, dict):
            return False
        status = entry.get("status") or {}
        status_str = str(status.get("status_str", "")).lower()
        if status_str == "error":
            raise ComfyExecutionError(
                f"ComfyUI execution failed for prompt_id '{prompt_id}' (history status=error)"
            )
        return bool(status.get("completed")) or status_str in {"success", "completed"}

    async def _wait_for_history_completion(
        self,
        prompt_id: str,
        *,
        grace_seconds: float = 5.0,
    ) -> bool:
        """Briefly poll history when the WebSocket closes or loses its completion event."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, grace_seconds)
        while True:
            if await self._history_completed(prompt_id):
                return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.25)

    async def _consume_websocket(
        self,
        ws: Any,
        prompt_id: str,
        *,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Consume events for one prompt on an already-connected WebSocket."""
        async for raw_msg in ws:
            if isinstance(raw_msg, bytes):
                continue
            event = json.loads(raw_msg)
            msg_type = event.get("type")
            data = event.get("data", {})

            if (
                msg_type == "progress"
                and on_progress is not None
                and data.get("prompt_id") in {None, prompt_id}
            ):
                val = int(data.get("value", 0))
                max_val = int(data.get("max", 0))
                if max_val > 0:
                    on_progress(val, max_val)

            if msg_type == "execution_error" and data.get("prompt_id") == prompt_id:
                raise ComfyExecutionError(
                    f"ComfyUI execution failed on node {data.get('node_id')}: "
                    f"{data.get('exception_message', 'unknown error')}"
                )

            if (
                msg_type == "executing"
                and data.get("prompt_id") == prompt_id
                and data.get("node") is None
            ):
                return

        if await self._wait_for_history_completion(prompt_id):
            return
        raise ComfyClientError(f"ComfyUI WebSocket closed before prompt_id '{prompt_id}' completed")

    async def queue_prompt_and_wait(
        self,
        workflow: dict[str, Any],
        *,
        client_id: str | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> str:
        """Connect first, queue second, and consume completion events for this prompt."""
        session_id = client_id or uuid.uuid4().hex
        prompt_id: str | None = None
        try:
            async with asyncio.timeout(self.timeout):
                async with websockets.connect(
                    self._ws_url(session_id),
                    open_timeout=self.timeout,
                ) as ws:
                    # Connecting before POST /prompt ensures fast jobs cannot finish
                    # before their event listener is registered.
                    prompt_id = await self.queue_prompt(workflow, client_id=session_id)
                    await self._consume_websocket(ws, prompt_id, on_progress=on_progress)
                    return prompt_id
        except websockets.ConnectionClosed as exc:
            if prompt_id is not None and await self._wait_for_history_completion(prompt_id):
                return prompt_id
            raise ComfyClientError(
                f"ComfyUI WebSocket disconnected before prompt_id "
                f"'{prompt_id or 'unknown'}' completed"
            ) from exc
        except TimeoutError as exc:
            if prompt_id is not None and await self._history_completed(prompt_id):
                return prompt_id
            raise ComfyTimeoutError(
                f"ComfyUI execution for prompt_id '{prompt_id or 'unknown'}' "
                f"timed out after {self.timeout}s"
            ) from exc

    async def wait_for_completion(
        self,
        prompt_id: str,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        client_id: str | None = None,
    ) -> None:
        """Listen for a previously queued prompt, with history recovery for fast jobs."""
        try:
            async with asyncio.timeout(self.timeout):
                async with websockets.connect(
                    self._ws_url(client_id),
                    open_timeout=self.timeout,
                ) as ws:
                    if await self._history_completed(prompt_id):
                        return
                    await self._consume_websocket(ws, prompt_id, on_progress=on_progress)
        except websockets.ConnectionClosed as exc:
            if await self._wait_for_history_completion(prompt_id):
                return
            raise ComfyClientError(
                f"ComfyUI WebSocket disconnected before prompt_id '{prompt_id}' completed"
            ) from exc
        except TimeoutError as exc:
            if await self._history_completed(prompt_id):
                return
            raise ComfyTimeoutError(
                f"ComfyUI execution for prompt_id '{prompt_id}' timed out after {self.timeout}s"
            ) from exc

    async def get_history(self, prompt_id: str) -> dict[str, Any]:
        """Fetch execution history metadata for a completed ``prompt_id``."""
        resp = await self._request_with_retry("GET", f"/history/{prompt_id}")
        history = resp.json()
        if prompt_id not in history:
            raise ComfyClientError(f"Prompt ID '{prompt_id}' not found in /history")
        return dict(history[prompt_id])

    async def download_outputs(
        self,
        history_entry: dict[str, Any],
        output_dir: Path,
    ) -> list[Path]:
        """Download all generated images or videos referenced in ``history_entry``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        used_names: set[str] = set()

        outputs = history_entry.get("outputs", {})
        for node_output in outputs.values():
            if not isinstance(node_output, dict):
                continue
            for media_key in ("images", "gifs", "videos"):
                for item in node_output.get(media_key, []):
                    filename = item.get("filename")
                    if not filename:
                        continue
                    if (
                        not isinstance(filename, str)
                        or Path(filename).name != filename
                        or "/" in filename
                        or "\\" in filename
                        or filename in {".", ".."}
                    ):
                        raise ComfyClientError(
                            f"Refusing unsafe ComfyUI output filename: {filename!r}"
                        )
                    params = {
                        "filename": filename,
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    }
                    resp = await self._request_with_retry("GET", "/view", params=params)
                    target_name = filename
                    if target_name in used_names:
                        stem = Path(filename).stem
                        suffix = Path(filename).suffix
                        counter = 1
                        while f"{stem}_{counter}{suffix}" in used_names:
                            counter += 1
                        target_name = f"{stem}_{counter}{suffix}"
                    used_names.add(target_name)
                    dest = output_dir / target_name
                    dest.write_bytes(resp.content)
                    downloaded.append(dest)

        return downloaded

    async def execute_workflow(
        self,
        workflow_path: Path,
        *,
        input_image_path: Path,
        prompt: str,
        seed: int = 42,
        lighting_preset: LightingPresetName | str = LightingPresetName.STUDIO_SOFTBOX,
        output_dir: Path,
        filename_prefix: str | None = None,
        negative_prompt: str | None = None,
        auxiliary_inputs: dict[str, Path] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> WorkflowExecutionResult:
        """Load, patch, execute (live or mock), and collect workflow outputs."""
        template = load_workflow(workflow_path)
        template_hash = compute_workflow_hash(template)
        lighting_cfg = _resolve_lighting_preset(lighting_preset)
        workflow_name = workflow_path.stem
        prefix = filename_prefix or f"{input_image_path.stem}_{workflow_name}"

        # ComfyUI stores uploaded files in a shared input namespace. Unique names prevent
        # concurrent SKUs with identical basenames from overwriting one another.
        if self.mock:
            uploaded_name = await self.upload_image(input_image_path)
        else:
            remote_name = f"ecom_{uuid.uuid4().hex}_{input_image_path.name}"
            uploaded_name = await self.upload_image(
                input_image_path,
                remote_name=remote_name,
                overwrite=False,
            )
        patched = patch_workflow(
            template,
            input_image_name=uploaded_name,
            prompt=prompt,
            seed=seed,
            lighting_preset=lighting_cfg.name,
            filename_prefix=prefix,
            negative_prompt=negative_prompt,
        )

        required_auxiliary_names = {
            str(node.get("inputs", {}).get("image"))
            for node in patched.values()
            if node.get("class_type") == "LoadImage"
            and isinstance(node.get("inputs", {}).get("image"), str)
            and node.get("_meta", {}).get("ecom_param") != "input_image"
        }
        supplied_auxiliary = auxiliary_inputs or {}
        missing_auxiliary = required_auxiliary_names - set(supplied_auxiliary)
        unexpected_auxiliary = set(supplied_auxiliary) - required_auxiliary_names
        if auxiliary_inputs is not None and (missing_auxiliary or unexpected_auxiliary):
            raise ComfyClientError(
                "Auxiliary workflow input mapping mismatch; "
                f"missing={sorted(missing_auxiliary)}, "
                f"unexpected={sorted(unexpected_auxiliary)}"
            )

        auxiliary_input_records: dict[str, dict[str, str]] = {}
        for node in patched.values():
            if node.get("class_type") != "LoadImage":
                continue
            current_name = node.get("inputs", {}).get("image")
            if not isinstance(current_name, str) or current_name not in supplied_auxiliary:
                continue
            auxiliary_path = supplied_auxiliary[str(current_name)]
            if not auxiliary_path.is_file():
                raise FileNotFoundError(f"Auxiliary workflow input not found: {auxiliary_path}")
            remote_name = (
                f"ecom_{uuid.uuid4().hex}_{auxiliary_path.name}"
                if not self.mock
                else auxiliary_path.name
            )
            uploaded_auxiliary_name = await self.upload_image(
                auxiliary_path,
                remote_name=remote_name,
                overwrite=False,
            )
            node["inputs"]["image"] = uploaded_auxiliary_name
            digest = hashlib.sha256()
            with auxiliary_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    digest.update(chunk)
            auxiliary_input_records[current_name] = {
                "source_path": str(auxiliary_path),
                "sha256": digest.hexdigest(),
                "comfyui_filename": uploaded_auxiliary_name,
            }

        patched_hash = compute_workflow_hash(patched)

        if self.mock:
            prompt_id, output_files = self._execute_mock(
                patched=patched,
                patched_hash=patched_hash,
                workflow_name=workflow_name,
                input_image_path=input_image_path,
                seed=seed,
                lighting_cfg=lighting_cfg,
                output_dir=output_dir,
                filename_prefix=prefix,
            )
        else:
            # ComfyUI replaces an existing WebSocket registered with the same clientId.
            # Each workflow execution therefore gets a distinct identity.
            execution_client_id = uuid.uuid4().hex
            prompt_id = await self.queue_prompt_and_wait(
                patched,
                client_id=execution_client_id,
                on_progress=on_progress,
            )
            history_entry = await self.get_history(prompt_id)
            output_files = await self.download_outputs(history_entry, output_dir)

        return WorkflowExecutionResult(
            prompt_id=prompt_id,
            workflow_name=workflow_name,
            workflow_hash=template_hash,
            patched_workflow_hash=patched_hash,
            seed=seed,
            lighting_preset=lighting_cfg.name,
            output_files=output_files,
            mock_mode=self.mock,
            auxiliary_inputs=auxiliary_input_records,
            patched_workflow=patched,
        )

    def _execute_mock(
        self,
        *,
        patched: dict[str, Any],
        patched_hash: str,
        workflow_name: str,
        input_image_path: Path,
        seed: int,
        lighting_cfg: LightingPresetConfig,
        output_dir: Path,
        filename_prefix: str,
    ) -> tuple[str, list[Path]]:
        """Generate deterministic synthetic fashion outputs without a GPU server."""
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(f"{patched_hash}:{seed}".encode()).hexdigest()
        prompt_id = f"mock-{digest[:16]}"
        rng = np.random.default_rng(int(digest[:8], 16))

        with Image.open(input_image_path) as src_img:
            base_rgb = src_img.convert("RGB")

        arr = np.asarray(base_rgb, dtype=np.float32)
        h, w, _ = arr.shape

        # Build a soft elliptical mask protecting the central garment while relighting
        # the surrounding scene deterministically based on lighting preset & seed.
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        norm_dist = ((yy - cy) / (0.38 * h)) ** 2 + ((xx - cx) / (0.34 * w)) ** 2
        bg_weight = np.clip((norm_dist - 0.65) / 0.85, 0.0, 1.0)[..., None]

        tint = np.array(lighting_cfg.rgb_tint, dtype=np.float32)
        # Subtle lighting gradient across the backdrop
        grad_x = np.linspace(-8.0, 8.0, w, dtype=np.float32)[None, :, None]
        bg_tint = np.clip(arr * tint + grad_x * (lighting_cfg.intensity - 0.8), 0.0, 255.0)

        # Deterministic micro-grain outside core garment + gentle relighting on garment
        garment_relight = np.clip(arr * (0.992 + 0.008 * tint), 0.0, 255.0)
        noise = rng.normal(0.0, 1.2, size=arr.shape).astype(np.float32)
        composed = garment_relight * (1.0 - bg_weight) + (bg_tint + noise) * bg_weight
        composed = np.clip(composed, 0.0, 255.0).astype(np.uint8)

        rendered_img = Image.fromarray(composed, mode="RGB")

        if _workflow_produces_video(patched, workflow_name):
            out_path = output_dir / f"{filename_prefix}_00001.webp"
            frames: list[Image.Image] = []
            for frame_idx in range(6):
                # Subtle studio wind/lighting shimmer in backdrop while keeping garment anchored
                phase = np.sin(frame_idx * np.pi / 3.0)
                shimmer = np.clip(
                    composed.astype(np.float32) + bg_weight * (phase * 6.0),
                    0.0,
                    255.0,
                ).astype(np.uint8)
                frame_img = Image.fromarray(shimmer, mode="RGB")
                if lighting_cfg.intensity != 1.0:
                    frame_img = ImageEnhance.Brightness(frame_img).enhance(1.0 + 0.01 * phase)
                frames.append(frame_img)

            frames[0].save(
                out_path,
                format="WEBP",
                save_all=True,
                append_images=frames[1:],
                duration=120,
                loop=0,
                quality=90,
            )
            return prompt_id, [out_path]

        out_path = output_dir / f"{filename_prefix}_00001.png"
        rendered_img.save(out_path, format="PNG")
        return prompt_id, [out_path]
