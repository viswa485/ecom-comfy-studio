"""Tests for the async ComfyUI client, workflow patching, and mock mode."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ecom_comfy.comfy_client import (
    ComfyClient,
    compute_workflow_hash,
    load_workflow,
    patch_workflow,
)
from ecom_comfy.models import LightingPresetName


def test_all_workflow_templates_are_valid_dags(workflows_dir: Path) -> None:
    templates = sorted(workflows_dir.glob("*.json"))
    assert [t.name for t in templates] == [
        "01_campaign_relocation.json",
        "02_digital_avatar_lookbook.json",
        "03_motion_from_stills.json",
    ]

    campaign = load_workflow(workflows_dir / "01_campaign_relocation.json")
    assert campaign["3"]["class_type"] == "BiRefNetRMBG"
    assert campaign["3"]["inputs"]["model"] == "BiRefNet-general"
    assert campaign["3"]["inputs"]["image"] == ["2", 0]

    for wf_path in templates:
        wf = load_workflow(wf_path)
        node_ids = set(wf.keys())
        for node_id, node in wf.items():
            for input_name, val in node["inputs"].items():
                if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                    msg = f"{wf_path.name} node {node_id}.{input_name} missing target {val[0]}"
                    assert val[0] in node_ids, msg


def test_patch_workflow_does_not_mutate_template_and_applies_params(
    workflows_dir: Path,
) -> None:
    wf_path = workflows_dir / "01_campaign_relocation.json"
    template = load_workflow(wf_path)
    original_hash = compute_workflow_hash(template)

    patched = patch_workflow(
        template,
        input_image_name="uploaded_trench.png",
        prompt="Parisian limestone courtyard",
        seed=777,
        lighting_preset=LightingPresetName.GOLDEN_HOUR,
        filename_prefix="SKU001_campaign",
    )

    assert compute_workflow_hash(template) == original_hash
    assert compute_workflow_hash(patched) != original_hash
    assert patched["2"]["inputs"]["image"] == "uploaded_trench.png"
    assert patched["5"]["inputs"]["text"] == ["18", 0]
    assert "Parisian limestone courtyard" in patched["18"]["inputs"]["campaign_brief"]
    assert "3800K golden hour" in patched["18"]["inputs"]["campaign_brief"]
    assert patched["12"]["inputs"]["seed"] == 777
    assert patched["17"]["inputs"]["filename_prefix"] == "SKU001_campaign"


@pytest.mark.asyncio
async def test_mock_execution_is_deterministic_for_still_and_motion(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    still_wf = workflows_dir / "01_campaign_relocation.json"
    motion_wf = workflows_dir / "03_motion_from_stills.json"

    async with ComfyClient(mock=True) as client:
        res_a = await client.execute_workflow(
            still_wf,
            input_image_path=sample_studio_image,
            prompt="minimalist studio backdrop",
            seed=101,
            lighting_preset=LightingPresetName.STUDIO_SOFTBOX,
            output_dir=tmp_path / "run_a",
            filename_prefix="sku_still",
        )
        res_b = await client.execute_workflow(
            still_wf,
            input_image_path=sample_studio_image,
            prompt="minimalist studio backdrop",
            seed=101,
            lighting_preset=LightingPresetName.STUDIO_SOFTBOX,
            output_dir=tmp_path / "run_b",
            filename_prefix="sku_still",
        )
        motion_res = await client.execute_workflow(
            motion_wf,
            input_image_path=sample_studio_image,
            prompt="gentle wind fabric motion",
            seed=101,
            lighting_preset=LightingPresetName.OVERCAST_STREET,
            output_dir=tmp_path / "run_motion",
            filename_prefix="sku_motion",
        )

    assert res_a.mock_mode is True
    assert res_a.prompt_id == res_b.prompt_id
    assert len(res_a.output_files) == 1
    assert res_a.output_files[0].suffix == ".png"
    assert res_a.output_files[0].read_bytes() == res_b.output_files[0].read_bytes()

    assert len(motion_res.output_files) == 1
    assert motion_res.output_files[0].suffix == ".webp"
    assert motion_res.output_files[0].exists()


@pytest.mark.asyncio
async def test_live_http_client_retry_upload_queue_history_and_download(
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    import json

    import httpx

    attempts = {"prompt": 0, "stats": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            attempts["stats"] += 1
            if attempts["stats"] == 1:
                return httpx.Response(503, text="temporarily busy")
            return httpx.Response(200, json={"system": {"comfyui_version": "0.3.0"}})
        if request.url.path == "/upload/image":
            return httpx.Response(200, json={"name": "uploaded.png", "subfolder": "ecom"})
        if request.url.path == "/prompt":
            attempts["prompt"] += 1
            if attempts["prompt"] == 1:
                return httpx.Response(503, text="busy")
            return httpx.Response(200, json={"prompt_id": "live-pid-123"})
        if request.url.path == "/history/live-pid-123":
            return httpx.Response(
                200,
                json={
                    "live-pid-123": {
                        "outputs": {
                            "17": {
                                "images": [
                                    {"filename": "out_00001.png", "subfolder": "", "type": "output"}
                                ]
                            }
                        }
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=b"PNGDATA")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://comfy.local", transport=transport) as http:
        client = ComfyClient(
            base_url="http://comfy.local",
            mock=False,
            max_retries=2,
            retry_backoff_seconds=0.0,
            http_client=http,
        )
        stats = await client.health_check()
        assert stats["system"]["comfyui_version"] == "0.3.0"
        assert attempts["stats"] == 2  # Safe GET retry after a transient 503.

        uploaded = await client.upload_image(sample_studio_image)
        assert uploaded == "ecom/uploaded.png"

        with pytest.raises(httpx.HTTPStatusError):
            await client.queue_prompt({"1": {"class_type": "LoadImage", "inputs": {}}})
        assert attempts["prompt"] == 1  # Never duplicate a generation POST.

        pid = await client.queue_prompt({"1": {"class_type": "LoadImage", "inputs": {}}})
        assert pid == "live-pid-123"
        assert attempts["prompt"] == 2

        history = await client.get_history(pid)
        downloaded = await client.download_outputs(history, tmp_path / "dl")
        assert len(downloaded) == 1
        assert downloaded[0].read_bytes() == b"PNGDATA"
        assert json.loads(json.dumps(stats))["system"]["comfyui_version"] == "0.3.0"


@pytest.mark.asyncio
async def test_live_node_preflight_reports_missing_custom_nodes() -> None:
    import httpx

    from ecom_comfy.comfy_client import ComfyClientError

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/object_info"
        return httpx.Response(
            200,
            json={
                "LoadImage": {"input": {}},
                "SaveImage": {"input": {}},
            },
        )

    async with httpx.AsyncClient(
        base_url="http://comfy.local",
        transport=httpx.MockTransport(handler),
    ) as http:
        client = ComfyClient(base_url="http://comfy.local", http_client=http)
        present = await client.validate_workflow_nodes(
            {
                "1": {"class_type": "LoadImage", "inputs": {}},
                "2": {"class_type": "SaveImage", "inputs": {}},
            }
        )
        assert present == {"LoadImage", "SaveImage"}

        with pytest.raises(ComfyClientError, match="missing required workflow node class"):
            await client.validate_workflow_nodes(
                {
                    "1": {"class_type": "EcomCameraMotion", "inputs": {}},
                }
            )


@pytest.mark.asyncio
async def test_queue_prompt_connects_websocket_before_submitting_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    events: list[str] = []
    queued: dict[str, object] = {}
    ws_urls: list[str] = []

    class FakeWS:
        def __init__(self) -> None:
            self._messages = iter(
                [
                    json.dumps(
                        {
                            "type": "executing",
                            "data": {"prompt_id": "ordered-prompt", "node": None},
                        }
                    )
                ]
            )

        async def __aenter__(self) -> FakeWS:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def __aiter__(self) -> FakeWS:
            return self

        async def __anext__(self) -> str:
            try:
                return next(self._messages)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    def websocket_connect(url: str, **kwargs: object) -> FakeWS:
        events.append("connect")
        ws_urls.append(url)
        return FakeWS()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            events.append("queue")
            queued.update(json.loads(request.content))
            return httpx.Response(200, json={"prompt_id": "ordered-prompt"})
        return httpx.Response(404)

    monkeypatch.setattr(
        "ecom_comfy.comfy_client.websockets.connect",
        websocket_connect,
    )
    async with httpx.AsyncClient(
        base_url="http://comfy.local",
        transport=httpx.MockTransport(handler),
    ) as http:
        client = ComfyClient(base_url="http://comfy.local", http_client=http)
        prompt_id = await client.queue_prompt_and_wait(
            {"1": {"class_type": "LoadImage", "inputs": {}}},
            client_id="execution-session-1",
        )

    assert prompt_id == "ordered-prompt"
    assert events == ["connect", "queue"]
    assert ws_urls[0].endswith("/ws?clientId=execution-session-1")
    assert queued["client_id"] == "execution-session-1"


@pytest.mark.asyncio
async def test_wait_for_completion_handles_progress_and_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ecom_comfy.comfy_client import ComfyExecutionError

    class FakeWS:
        def __init__(self, messages: list[str | bytes]) -> None:
            self._messages = iter(messages)

        async def __aenter__(self) -> FakeWS:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def __aiter__(self) -> FakeWS:
            return self

        async def __anext__(self) -> str | bytes:
            try:
                return next(self._messages)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    progress_events: list[tuple[int, int]] = []
    ok_msgs: list[str | bytes] = [
        b"\x00\x01preview",
        json.dumps({"type": "progress", "data": {"prompt_id": "p1", "value": 5, "max": 10}}),
        json.dumps({"type": "executing", "data": {"prompt_id": "p1", "node": None}}),
    ]
    monkeypatch.setattr(
        "ecom_comfy.comfy_client.websockets.connect",
        lambda *args, **kwargs: FakeWS(ok_msgs),
    )
    client = ComfyClient(mock=False)

    async def no_history(_prompt_id: str) -> bool:
        return False

    monkeypatch.setattr(client, "_history_completed", no_history)
    await client.wait_for_completion("p1", on_progress=lambda v, m: progress_events.append((v, m)))
    assert progress_events == [(5, 10)]

    err_msgs: list[str | bytes] = [
        json.dumps(
            {
                "type": "execution_error",
                "data": {"prompt_id": "p2", "node_id": "12", "exception_message": "OOM"},
            }
        )
    ]
    monkeypatch.setattr(
        "ecom_comfy.comfy_client.websockets.connect",
        lambda *args, **kwargs: FakeWS(err_msgs),
    )
    with pytest.raises(ComfyExecutionError, match="OOM"):
        await client.wait_for_completion("p2")


def test_visual_workflows_use_the_repository_brand_prompt_node(
    workflows_dir: Path,
) -> None:
    for workflow_name in ("01_campaign_relocation.json", "02_digital_avatar_lookbook.json"):
        workflow = load_workflow(workflows_dir / workflow_name)
        brand_nodes = [
            (node_id, node)
            for node_id, node in workflow.items()
            if node["class_type"] == "EcomBrandPrompt"
        ]
        assert len(brand_nodes) == 1, workflow_name
        brand_id, _ = brand_nodes[0]
        positive_prompt_nodes = [
            node
            for node in workflow.values()
            if node.get("_meta", {}).get("ecom_param") == "prompt"
        ]
        assert len(positive_prompt_nodes) == 1, workflow_name
        assert positive_prompt_nodes[0]["inputs"]["text"] == [brand_id, 0]


def test_still_to_video_workflow_uses_camera_motion_and_video_export(
    workflows_dir: Path,
) -> None:
    workflow = load_workflow(workflows_dir / "03_motion_from_stills.json")
    camera_nodes = [
        (node_id, node)
        for node_id, node in workflow.items()
        if node["class_type"] == "EcomCameraMotion"
    ]
    assert len(camera_nodes) == 1
    camera_id, _ = camera_nodes[0]
    video_nodes = [node for node in workflow.values() if node["class_type"] == "VHS_VideoCombine"]
    assert len(video_nodes) == 1
    assert video_nodes[0]["inputs"]["images"] == [camera_id, 0]
    assert video_nodes[0]["inputs"]["format"] == "video/h264-mp4"


@pytest.mark.asyncio
async def test_concurrent_live_executions_use_unique_upload_and_session_ids(
    monkeypatch: pytest.MonkeyPatch,
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    client = ComfyClient(mock=False)
    first_source = tmp_path / "sku-a" / "product.png"
    second_source = tmp_path / "sku-b" / "product.png"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    first_source.write_bytes(sample_studio_image.read_bytes())
    second_source.write_bytes(sample_studio_image.read_bytes())

    uploaded_names: list[str] = []
    queued_sessions: list[str] = []
    patched_input_names: list[str] = []

    async def fake_upload(
        image_path: Path,
        *,
        remote_name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        assert overwrite is False
        assert remote_name is not None
        uploaded_names.append(remote_name)
        return remote_name

    async def fake_queue_and_wait(
        workflow: dict[str, object],
        *,
        client_id: str | None = None,
        on_progress: object = None,
    ) -> str:
        assert client_id is not None
        queued_sessions.append(client_id)
        patched_input_names.append(str(workflow["2"]["inputs"]["image"]))
        return f"prompt-{client_id}"

    async def fake_history(_prompt_id: str) -> dict[str, object]:
        return {}

    async def fake_download(
        _history: dict[str, object],
        output_dir: Path,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "generated.png"
        output_path.write_bytes(b"synthetic-output")
        return [output_path]

    monkeypatch.setattr(client, "upload_image", fake_upload)
    monkeypatch.setattr(client, "queue_prompt_and_wait", fake_queue_and_wait)
    monkeypatch.setattr(client, "get_history", fake_history)
    monkeypatch.setattr(client, "download_outputs", fake_download)

    workflow_path = workflows_dir / "01_campaign_relocation.json"
    await asyncio.gather(
        client.execute_workflow(
            workflow_path,
            input_image_path=first_source,
            prompt="first product",
            output_dir=tmp_path / "out-a",
        ),
        client.execute_workflow(
            workflow_path,
            input_image_path=second_source,
            prompt="second product",
            output_dir=tmp_path / "out-b",
        ),
    )

    assert len(uploaded_names) == 2
    assert len(set(uploaded_names)) == 2
    assert len(queued_sessions) == 2
    assert len(set(queued_sessions)) == 2
    assert len(set(patched_input_names)) == 2


@pytest.mark.asyncio
async def test_avatar_workflow_preserves_static_avatar_and_mask_inputs(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    wf_path = workflows_dir / "02_digital_avatar_lookbook.json"
    async with ComfyClient(mock=True) as client:
        result = await client.execute_workflow(
            wf_path,
            input_image_path=sample_studio_image,
            prompt="studio lookbook",
            seed=123,
            lighting_preset=LightingPresetName.STUDIO_SOFTBOX,
            output_dir=tmp_path / "avatar",
            filename_prefix="SKU-AVATAR",
        )

    workflow = result.patched_workflow
    assert workflow["2"]["inputs"]["image"] == sample_studio_image.name
    assert workflow["3"]["inputs"]["image"] == "consented_avatar_base.png"
    assert workflow["5"]["inputs"]["image"] == "avatar_tryon_mask.png"
    assert "4" not in workflow  # Removed unused/unconnected garment-alpha input.
    assert workflow["9"]["class_type"] == "IPAdapterAdvanced"
    assert workflow["9"]["inputs"]["ipadapter"] == ["20", 0]
    assert workflow["9"]["inputs"]["clip_vision"] == ["21", 0]
    assert workflow["9"]["inputs"]["attn_mask"] == ["5", 1]
    assert workflow["21"]["class_type"] == "CLIPVisionLoader"


@pytest.mark.asyncio
async def test_auxiliary_inputs_are_uploaded_and_patched(
    workflows_dir: Path,
    sample_studio_image: Path,
    tmp_path: Path,
) -> None:
    auxiliary_root = tmp_path / "workflow-inputs"
    avatar_dir = auxiliary_root / "SKU-AVATAR" / "02_digital_avatar_lookbook"
    avatar_dir.mkdir(parents=True)
    avatar_image = avatar_dir / "consented_avatar_base.png"
    tryon_mask = avatar_dir / "avatar_tryon_mask.png"
    avatar_image.write_bytes(sample_studio_image.read_bytes())
    tryon_mask.write_bytes(sample_studio_image.read_bytes())

    async with ComfyClient(mock=True) as client:
        result = await client.execute_workflow(
            workflows_dir / "02_digital_avatar_lookbook.json",
            input_image_path=sample_studio_image,
            prompt="studio lookbook",
            seed=123,
            output_dir=tmp_path / "avatar-with-inputs",
            auxiliary_inputs={
                "consented_avatar_base.png": avatar_image,
                "avatar_tryon_mask.png": tryon_mask,
            },
        )

    assert result.patched_workflow["3"]["inputs"]["image"] == "consented_avatar_base.png"
    assert result.patched_workflow["5"]["inputs"]["image"] == "avatar_tryon_mask.png"


@pytest.mark.asyncio
async def test_download_outputs_rejects_path_traversal(tmp_path: Path) -> None:
    from ecom_comfy.comfy_client import ComfyClient, ComfyClientError

    client = ComfyClient(mock=False)
    history = {
        "outputs": {
            "17": {"images": [{"filename": "../outside.png", "subfolder": "", "type": "output"}]}
        }
    }
    with pytest.raises(ComfyClientError, match="unsafe ComfyUI output filename"):
        await client.download_outputs(history, tmp_path / "downloads")


def test_load_workflow_rejects_missing_links_self_links_and_cycles(tmp_path: Path) -> None:
    import json

    from ecom_comfy.comfy_client import ComfyClientError

    dangling = tmp_path / "dangling.json"
    dangling.write_text(
        json.dumps({"1": {"class_type": "SaveImage", "inputs": {"images": ["99", 0]}}}),
        encoding="utf-8",
    )
    with pytest.raises(ComfyClientError, match="missing node '99'"):
        load_workflow(dangling)

    self_ref = tmp_path / "self.json"
    self_ref.write_text(
        json.dumps({"1": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}}}),
        encoding="utf-8",
    )
    with pytest.raises(ComfyClientError, match="self-reference"):
        load_workflow(self_ref)

    cyclic = tmp_path / "cycle.json"
    cyclic.write_text(
        json.dumps(
            {
                "1": {"class_type": "NodeA", "inputs": {"x": ["2", 0]}},
                "2": {"class_type": "NodeB", "inputs": {"y": ["1", 0]}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ComfyClientError, match="cycle"):
        load_workflow(cyclic)


def test_patch_workflow_patches_untagged_positive_prompt_titles() -> None:
    generic = {
        "1": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "old text"},
            "_meta": {"title": "Positive Prompt"},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "blurry"},
            "_meta": {"title": "Negative Prompt"},
        },
    }
    patched = patch_workflow(
        generic,
        input_image_name="img.png",
        prompt="linen blazer",
        seed=7,
        negative_prompt="bad hands",
    )
    assert "linen blazer" in patched["1"]["inputs"]["text"]
    assert patched["2"]["inputs"]["text"] == "bad hands"


@pytest.mark.asyncio
async def test_download_outputs_disambiguates_duplicate_filenames(tmp_path: Path) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=f"bytes:{request.url.params['subfolder']}".encode())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://comfy.local", transport=transport) as http:
        client = ComfyClient(base_url="http://comfy.local", mock=False, http_client=http)
        history = {
            "outputs": {
                "10": {"images": [{"filename": "img.png", "subfolder": "a", "type": "output"}]},
                "11": {"images": [{"filename": "img.png", "subfolder": "b", "type": "output"}]},
            }
        }
        downloaded = await client.download_outputs(history, tmp_path / "downloads")

    assert len(downloaded) == 2
    assert len({p.name for p in downloaded}) == 2
    assert downloaded[0].read_bytes() == b"bytes:a"
    assert downloaded[1].read_bytes() == b"bytes:b"
