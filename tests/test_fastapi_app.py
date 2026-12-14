import asyncio
import threading
import time
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import gradio_ui_full
from gradio_ui_full import app, parse_model_name

client = TestClient(app)


def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_frontend_serve():
    # Only passes if build exists
    if (gradio_ui_full.FRONTEND_DIST_DIR / "index.html").exists():
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


def test_model_parse_logic():
    """Test model name parsing - uses test placeholder model names"""
    # parse_model_name returns (provider, tier, model_name)
    assert parse_model_name("LITELLM_SMART") == ("litellm", "smart", None)
    assert parse_model_name("OLLAMA_FAST") == ("ollama", "fast", None)
    assert parse_model_name("GEMINI") == ("litellm", "fast", None)
    # Test dynamic format: PROVIDER:model_name (using test placeholders)
    assert parse_model_name("LITELLM:test-model") == ("litellm", "smart", "test-model")
    assert parse_model_name("OLLAMA:test-ollama-model") == ("ollama", "smart", "test-ollama-model")


def test_reset_endpoint():
    with patch("gradio_ui_full.clearallfiles") as mock_clear:
        response = client.post("/api/docqa/reset")
    assert response.status_code == 200
    assert response.json()["status"] == "Database reset"
    mock_clear.assert_called_once()


# ---------------------------------------------------------------------------
# Static file serving: path traversal and status codes
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """Point the app's on-disk locations at a throwaway repo layout."""
    dist = tmp_path / "frontend" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>spa</html>")
    (dist / "assets" / "app.js").write_text("console.log('ok')")
    secret_dir = tmp_path / "config"
    secret_dir.mkdir()
    (secret_dir / ".env").write_text("SECRET=do-not-leak")
    uploads = tmp_path / "data" / "uploads"
    uploads.mkdir(parents=True)
    generated = tmp_path / "helper_functions" / "data"
    generated.mkdir(parents=True)

    monkeypatch.setattr(gradio_ui_full, "REPO_DIR", tmp_path)
    monkeypatch.setattr(gradio_ui_full, "FRONTEND_DIST_DIR", dist)
    monkeypatch.setattr(gradio_ui_full, "IMAGE_UPLOAD_DIR", uploads)
    monkeypatch.setattr(gradio_ui_full, "GENERATED_IMAGE_DIR", generated)
    monkeypatch.setattr(gradio_ui_full, "PLAYGROUND_DIR", tmp_path / "playground")
    return tmp_path


def _raw_get(raw_path: str):
    """GET a percent-encoded path; %2F keeps traversal segments out of client-side normalization."""
    return client.get(raw_path)


@pytest.mark.parametrize("raw_path", [
    "/..%2F..%2Fconfig%2F.env",
    "/..%2Fconfig%2F.env",
    "/%2E%2E%2F%2E%2E%2Fconfig%2F.env",
    "/assets%2F..%2F..%2F..%2Fconfig%2F.env",
])
def test_spa_route_blocks_relative_traversal(fake_repo, raw_path):
    response = _raw_get(raw_path)
    assert "do-not-leak" not in response.text
    assert response.status_code == 404


def test_spa_route_blocks_absolute_component(fake_repo):
    target = (fake_repo / "config" / ".env").as_posix()
    response = _raw_get("/" + target.replace("/", "%2F"))
    assert "do-not-leak" not in response.text
    assert response.status_code == 404

    response = _raw_get("/%2Fetc%2Fhosts")
    assert response.status_code == 404
    assert "localhost" not in response.text


def test_spa_serves_assets_and_falls_back_to_index(fake_repo):
    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "console.log" in asset.text

    route = client.get("/memory-palace/some/route")
    assert route.status_code == 200
    assert "spa" in route.text


def test_unknown_api_route_returns_404(fake_repo):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json()["detail"] == "API route not found"


def test_missing_frontend_build_returns_503(fake_repo):
    (fake_repo / "frontend" / "dist" / "index.html").unlink()
    response = client.get("/")
    assert response.status_code == 503


def test_serve_file_status_codes(fake_repo):
    image = fake_repo / "helper_functions" / "data" / "gen_abc.png"
    image.write_bytes(b"\x89PNG")

    ok = client.get("/api/files/helper_functions/data/gen_abc.png")
    assert ok.status_code == 200

    absolute = client.get(f"/api/files/{image.as_posix()}")
    assert absolute.status_code == 200

    assert client.get("/api/files/helper_functions/data/missing.png").status_code == 404
    assert client.get("/api/files/config/.env").status_code == 403
    assert _raw_get("/api/files/helper_functions%2Fdata%2F..%2F..%2Fconfig%2F.env").status_code == 403

    outside = fake_repo / "outside.png"
    outside.write_bytes(b"\x89PNG")
    assert client.get("/api/files/outside.png").status_code == 403


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

def _cors_app(monkeypatch, environment, origins="", regex=""):
    monkeypatch.setattr(gradio_ui_full.config, "cors_environment", environment, raising=False)
    monkeypatch.setattr(gradio_ui_full.config, "cors_allowed_origins", origins, raising=False)
    monkeypatch.setattr(gradio_ui_full.config, "cors_allow_origin_regex", regex, raising=False)
    test_app = FastAPI()
    gradio_ui_full.configure_cors(test_app)

    @test_app.get("/ping")
    def ping():
        return {"ok": True}

    return TestClient(test_app)


@pytest.mark.parametrize("environment,origins", [
    ("development", ""),
    ("development", "*"),
    ("production", "*"),
    ("production", "https://app.example.com"),
])
def test_cors_never_reflects_arbitrary_origin_with_credentials(monkeypatch, environment, origins):
    cors_client = _cors_app(monkeypatch, environment, origins)
    response = cors_client.get("/ping", headers={"Origin": "https://evil.example"})
    assert response.headers.get("access-control-allow-origin") not in ("https://evil.example", "*")


def test_cors_development_allows_local_dev_servers(monkeypatch):
    cors_client = _cors_app(monkeypatch, "development")
    for origin in ("http://localhost:5173", "http://127.0.0.1:7860", "http://localhost"):
        response = cors_client.get("/ping", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == origin
        assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_production_uses_configured_origins(monkeypatch):
    cors_client = _cors_app(monkeypatch, "production", "https://app.example.com")
    allowed = cors_client.get("/ping", headers={"Origin": "https://app.example.com"})
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.com"
    local = cors_client.get("/ping", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in local.headers


def test_cors_rejects_match_everything_regex(monkeypatch):
    settings = None
    monkeypatch.setattr(gradio_ui_full.config, "cors_environment", "production", raising=False)
    monkeypatch.setattr(gradio_ui_full.config, "cors_allowed_origins", "", raising=False)
    monkeypatch.setattr(gradio_ui_full.config, "cors_allow_origin_regex", ".*", raising=False)
    settings = gradio_ui_full.build_cors_settings()
    assert "allow_origin_regex" not in settings
    assert "*" not in settings["allow_origins"]


# ---------------------------------------------------------------------------
# Model selection is threaded through to analyzers and fun tools
# ---------------------------------------------------------------------------

def test_analyze_endpoints_pass_selected_model():
    for route, target in (
        ("/api/analyze/youtube", "analyze_ytvideo"),
        ("/api/analyze/article", "analyze_article"),
        ("/api/analyze/media", "analyze_media"),
    ):
        with patch(f"gradio_ui_full.{target}", return_value={"message": "ok"}) as mock_analyzer:
            mock_analyzer.__name__ = target
            response = client.post(route, json={"url": "https://youtu.be/abc", "memorize": True,
                                                "model_name": "OLLAMA:test-model"})
        assert response.status_code == 200
        mock_analyzer.assert_called_once_with("https://youtu.be/abc", True, model_name="OLLAMA:test-model")


def test_analyze_file_passes_selected_model():
    with patch("gradio_ui_full.analyze_file", return_value={"message": "ok"}) as mock_analyze:
        response = client.post(
            "/api/analyze/file",
            files={"files": ("notes.txt", b"hello", "text/plain")},
            data={"memorize": "false", "model_name": "LITELLM:test-model"},
        )
    assert response.status_code == 200
    assert mock_analyze.call_args.kwargs["model_name"] == "LITELLM:test-model"


def test_bare_trip_and_cravings_models_are_normalized():
    with patch("gradio_ui_full.generate_trip_plan", return_value="plan") as mock_trip:
        response = client.post("/api/fun/trip", json={"city": "Paris", "days": "2", "model_name": "test-bare-model"})
    assert response.status_code == 200
    assert mock_trip.call_args.args[2] == "LITELLM:test-bare-model"

    with patch("gradio_ui_full.craving_satisfier", return_value="food") as mock_food:
        response = client.post("/api/fun/cravings", json={"city": "Austin", "cuisine": "bbq",
                                                          "model_name": "test-bare-model"})
    assert response.status_code == 200
    assert mock_food.call_args.args == ("Austin", "bbq", "LITELLM:test-bare-model")


def test_cravings_requires_city():
    with patch("gradio_ui_full.craving_satisfier") as mock_food:
        response = client.post("/api/fun/cravings", json={"city": " ", "cuisine": "bbq"})
    assert response.status_code == 400
    mock_food.assert_not_called()


# ---------------------------------------------------------------------------
# Image edit source restriction
# ---------------------------------------------------------------------------

def test_image_edit_rejects_paths_outside_uploads(fake_repo):
    (fake_repo / "config" / "secret.png").write_bytes(b"x")
    with patch("gradio_ui_full.tool.run_edit_unified") as mock_edit:
        for path in (str(fake_repo / "config" / "secret.png"), "data/uploads/../../config/secret.png", "/etc/hosts"):
            response = client.post("/api/image/edit", json={"img_path": path, "prompt": "p"})
            assert response.status_code == 403, path
    mock_edit.assert_not_called()


def test_image_upload_then_edit_round_trip(fake_repo):
    upload = client.post("/api/image/upload", files={"file": ("cat.png", b"\x89PNG", "image/png")})
    assert upload.status_code == 200
    file_path = upload.json()["file_path"]
    assert file_path.startswith("data/uploads/")

    edited = fake_repo / "helper_functions" / "data" / "edit_1.png"
    edited.write_bytes(b"\x89PNG")
    with patch("gradio_ui_full.tool.run_edit_unified", return_value=str(edited)) as mock_edit:
        response = client.post("/api/image/edit", json={"img_path": file_path, "prompt": "p"})
    assert response.status_code == 200
    assert response.json()["image_path"] == "helper_functions/data/edit_1.png"
    assert Path(mock_edit.call_args.args[0]).parent == (fake_repo / "data" / "uploads").resolve()
    assert client.get(f"/api/files/{response.json()['image_path']}").status_code == 200


def test_image_upload_rejects_non_images(fake_repo):
    response = client.post("/api/image/upload", files={"file": ("run.sh", b"echo", "text/plain")})
    assert response.status_code == 400


def test_image_generate_error_is_readable():
    with patch("gradio_ui_full.tool.run_generate_unified", side_effect=Exception("quota exceeded")):
        response = client.post("/api/image/generate", json={"prompt": "p"})
    assert response.status_code == 500
    assert "quota exceeded" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Streaming errors
# ---------------------------------------------------------------------------

def test_docqa_stream_missing_index_is_400(tmp_path, monkeypatch):
    monkeypatch.setattr(gradio_ui_full, "VECTOR_FOLDER", str(tmp_path / "missing"))
    with patch("helper_functions.chat_stream.get_client"):
        response = client.post("/api/docqa/ask_stream", json={"message": "q", "model_name": "LITELLM_SMART"})
    assert response.status_code == 400
    assert "Index not found" in response.json()["detail"]


def test_docqa_stream_mid_stream_error_yields_text():
    def broken_gen():
        yield "partial"
        raise RuntimeError("upstream disconnected")

    with patch("gradio_ui_full.prepare_chat_stream", return_value=Mock(response_gen=broken_gen())):
        response = client.post("/api/docqa/ask_stream", json={"message": "q", "model_name": "LITELLM_SMART"})
    assert response.status_code == 200
    assert response.text.startswith("partial")
    assert "Error: upstream disconnected" in response.text


def test_docqa_stream_error_before_first_chunk_yields_text():
    def failing_gen():
        raise RuntimeError("all models failed")
        yield  # pragma: no cover

    with patch("gradio_ui_full.prepare_chat_stream", return_value=Mock(response_gen=failing_gen())):
        response = client.post("/api/docqa/ask_stream", json={"message": "q", "model_name": "LITELLM_SMART"})
    assert response.text == "Error: all models failed"


def test_memory_stream_empty_palace_is_400():
    with patch("gradio_ui_full.prepare_memory_stream", side_effect=ValueError("Memory Palace is empty.")):
        response = client.post("/api/memory_palace/ask_stream", json={"message": "q"})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_ask_query_uses_index_embedding_client(tmp_path, monkeypatch):
    monkeypatch.setattr(gradio_ui_full, "VECTOR_FOLDER", str(tmp_path))
    chat_client = Mock()
    chat_client.chat_completion.return_value = "answer"
    with patch("gradio_ui_full.retrieve_context", return_value="ctx") as mock_retrieve, \
         patch("gradio_ui_full.get_client", return_value=chat_client) as mock_get_client:
        assert gradio_ui_full.ask_query("q", "OLLAMA:test-model") == "answer"
    mock_retrieve.assert_called_once_with("q", str(tmp_path))
    mock_get_client.assert_called_once_with(provider="ollama", model_tier="smart", model_name="test-model")


# ---------------------------------------------------------------------------
# Blocking work stays off the event loop
# ---------------------------------------------------------------------------

def test_slow_trip_request_does_not_block_health():
    started = threading.Event()

    def slow_trip(*args, **kwargs):
        started.set()
        time.sleep(1.0)
        return "plan"

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
            trip_task = asyncio.create_task(
                async_client.post("/api/fun/trip", json={"city": "Paris", "days": "2", "model_name": "LITELLM_FAST"})
            )
            while not started.is_set():
                await asyncio.sleep(0.01)
            t0 = time.perf_counter()
            health = await async_client.get("/api/health")
            health_elapsed = time.perf_counter() - t0
            trip = await trip_task
            return health, health_elapsed, trip

    with patch("gradio_ui_full.generate_trip_plan", side_effect=slow_trip):
        health, health_elapsed, trip = asyncio.run(scenario())

    assert health.status_code == 200
    assert trip.json() == {"plan": "plan"}
    assert health_elapsed < 0.5
