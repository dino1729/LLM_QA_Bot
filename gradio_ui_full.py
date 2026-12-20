import os
import sys
import logging
import asyncio
import tempfile
import shutil
import uuid
import re
import json
from typing import List, Optional, Any
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from helper_functions.chat_stream import ChatStreamSetupError, prepare_chat_stream, retrieve_context
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv

# Anchor on-disk locations to the repo so serving does not depend on the CWD.
REPO_DIR = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = REPO_DIR / "frontend" / "dist"
IMAGE_UPLOAD_DIR = REPO_DIR / "data" / "uploads"
GENERATED_IMAGE_DIR = REPO_DIR / "helper_functions" / "data"
PLAYGROUND_DIR = REPO_DIR / "playground"


def _sanitize_upload_filename(raw_filename: str) -> str:
    """Sanitize an upload filename to prevent path traversal and collisions.

    1. Extracts basename to strip directory components.
    2. Keeps only safe characters (letters, numbers, dash, underscore, dot).
    3. Adds a UUID prefix to avoid filename collisions.
    """
    raw_name = os.path.basename(raw_filename) if raw_filename else "upload"
    safe_name = re.sub(r'[^a-zA-Z0-9._-]', '_', raw_name)
    if not safe_name or safe_name.strip('.') == '':
        safe_name = "upload"
    return f"{uuid.uuid4().hex[:8]}_{safe_name}"

# Import helpers
from helper_functions.chat_generation_with_internet import (
    answer_with_context,
    build_search_query,
    format_quick_web_context,
    get_quick_web_sources,
    get_weather_data,
    internet_connected_chatbot,
    query_requires_web_search,
)
from helper_functions.trip_planner import generate_trip_plan
from helper_functions.food_planner import craving_satisfier
from helper_functions.analyzers import analyze_article, analyze_ytvideo, analyze_media, analyze_file, clearallfiles
from helper_functions.chat_generation import normalize_model_name, parse_model_name
from helper_functions import gptimage_tool as tool
from helper_functions.llm_client import get_client, list_available_models
from helper_functions.memory_palace_local import (
    save_memory,
    search_memories,
    prepare_memory_stream,
    reset_memory_palace
)
from wiki.web_atlas import create_wiki_router
from config import config

# Load env vars
load_dotenv()

# Configure logging
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
VECTOR_FOLDER = config.VECTOR_FOLDER
SUMMARY_FOLDER = config.SUMMARY_FOLDER
qa_template = config.ques_template  # Plain string template with {context_str} and {query_str}

# Lock for serializing concurrent API requests
api_lock = asyncio.Lock()
internet_chat_lock = asyncio.Lock()

app = FastAPI(title="LLM QA Bot API")
app.include_router(create_wiki_router())


# Any localhost / 127.0.0.1 origin on any port (Vite dev server, preview, etc.)
LOCAL_DEV_ORIGIN_REGEX = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"

LOCALHOST_FALLBACK_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:7860",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:7860",
]


def build_cors_settings() -> dict:
    """
    Build CORSMiddleware kwargs from environment variables (priority) or config.yml:
    - ALLOWED_ORIGINS / cors.allowed_origins: comma-separated list of allowed origins
    - CORS_ALLOW_ORIGIN_REGEX / cors.allow_origin_regex: regex for dynamic subdomains
    - ENVIRONMENT / cors.environment: "development" or "production" (default)

    Credentials are allowed, so a wildcard origin is never used: Starlette
    would reflect any Origin back with credentials. A configured "*" is
    ignored in every environment. Development additionally allows any
    localhost/127.0.0.1 origin so the Vite dev server keeps working. Production
    uses only the configured origins, falling back to localhost when none are set.
    """
    environment = str(getattr(config, "cors_environment", "production") or "production").lower().strip()
    allowed_origins_raw = getattr(config, "cors_allowed_origins", "") or ""
    allow_origin_regex = getattr(config, "cors_allow_origin_regex", "") or ""
    is_development = environment == "development"

    allowed_origins: List[str] = []
    for origin in str(allowed_origins_raw).split(","):
        origin = origin.strip()
        if not origin:
            continue
        if origin == "*":
            logger.error(
                "CORS: Wildcard '*' origin is not allowed because credentials are enabled. "
                "List explicit origins in ALLOWED_ORIGINS or cors.allowed_origins. Skipping '*'."
            )
            continue
        if origin.startswith("http://") or origin.startswith("https://"):
            allowed_origins.append(origin.rstrip("/"))
        else:
            logger.warning(f"CORS: Invalid origin '{origin}' skipped. Origins must start with http:// or https://")

    validated_regex: Optional[str] = None
    if allow_origin_regex:
        if allow_origin_regex.strip() in {".*", ".+", "^.*$", "^.+$"}:
            logger.error("CORS: Match-everything origin regex is not allowed with credentials. Ignoring it.")
        else:
            try:
                re.compile(allow_origin_regex)
                validated_regex = allow_origin_regex
                logger.info(f"CORS: Using origin regex pattern: {allow_origin_regex}")
            except re.error as e:
                logger.error(f"CORS: Invalid regex pattern '{allow_origin_regex}': {e}. Ignoring regex.")

    if is_development:
        validated_regex = (
            f"(?:{validated_regex})|(?:{LOCAL_DEV_ORIGIN_REGEX})" if validated_regex else LOCAL_DEV_ORIGIN_REGEX
        )
        logger.info("CORS: Development mode allows localhost and 127.0.0.1 origins on any port")
    elif not allowed_origins and not validated_regex:
        logger.error(
            "CORS: No valid origins configured for production! "
            "Set ALLOWED_ORIGINS (comma-separated URLs) or cors.allowed_origins in config.yml. "
            "Falling back to localhost origins."
        )
        allowed_origins = list(LOCALHOST_FALLBACK_ORIGINS)

    logger.info(f"CORS: Configured with {len(allowed_origins)} explicit origin(s)")
    for origin in allowed_origins[:5]:
        logger.info(f"  - {origin}")
    if len(allowed_origins) > 5:
        logger.info(f"  ... and {len(allowed_origins) - 5} more")

    cors_kwargs = {
        "allow_credentials": True,
        "allow_methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
        "allow_headers": ["*"],
        "allow_origins": allowed_origins,
    }
    if validated_regex:
        cors_kwargs["allow_origin_regex"] = validated_regex
    return cors_kwargs


def configure_cors(app: FastAPI) -> None:
    """Attach CORSMiddleware using build_cors_settings()."""
    app.add_middleware(CORSMiddleware, **build_cors_settings())


# Configure CORS with secure, environment-driven settings
configure_cors(app)

# --- Helper Classes & Functions ---

class FileWrapper:
    """Wrapper to mimic Gradio file object for analyzers"""
    def __init__(self, path):
        self.name = path

def _model_or_default(model_name, default):
    """Normalize a selector, falling back to a config default for empty values."""
    return normalize_model_name(model_name or default) or default


def ask_query(question, model_name=None):
    """Answer a question from the document index (non-streaming RAG).

    Retrieval embeds with the index's embedding client; the selected model
    only generates the answer.
    """
    model_name = model_name or config.default_chat_model_name
    try:
        context = retrieve_context(question, VECTOR_FOLDER)
    except ChatStreamSetupError as e:
        return str(e)

    try:
        provider, tier, actual_model = parse_model_name(model_name)
        client = get_client(provider=provider, model_tier=tier, model_name=actual_model)
        prompt = qa_template.format(context_str=context, query_str=question)
        return client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            max_tokens=config.max_tokens
        )
    except Exception as e:
        logger.error(f"Error querying index: {e}")
        return f"Error: {str(e)}"


def _guarded_text_stream(gen, label):
    """Yield chunks from a sync generator; on failure yield a readable error instead of ending silently."""
    produced = False
    try:
        for chunk in gen:
            produced = True
            yield chunk
    except Exception as e:
        logger.error(f"Error during {label} stream: {e}")
        prefix = "\n\n" if produced else ""
        yield f"{prefix}Error: {e}"


# --- Pydantic Models ---
# Default values are loaded from config.yml via config module

class AnalyzeUrlRequest(BaseModel):
    url: str
    memorize: bool = False
    model_name: str = config.default_analyze_model_name

class ChatRequest(BaseModel):
    message: str
    history: List[List[str]] = []
    model_name: str = config.default_chat_model_name

class InternetChatRequest(BaseModel):
    message: str
    history: List[List[str]]
    model_name: str = config.default_internet_chat_model_name
    max_tokens: int = 4096
    temperature: float = 0.5

class TripRequest(BaseModel):
    city: str
    days: str
    model_name: Optional[str] = config.default_trip_model_name

class CravingRequest(BaseModel):
    city: str
    cuisine: str
    model_name: Optional[str] = config.default_cravings_model_name

class ImageGenRequest(BaseModel):
    prompt: str
    enhanced_prompt: str = ""
    size: str = "1024x1024"
    provider: str = config.default_image_provider

class ImageEditRequest(BaseModel):
    img_path: str
    prompt: str
    enhanced_prompt: str = ""
    size: str = "1024x1024"
    provider: str = config.default_image_provider

class PromptEnhanceRequest(BaseModel):
    prompt: str
    provider: str = config.default_image_provider

class SurpriseRequest(BaseModel):
    provider: str = config.default_image_provider

class MemorySaveRequest(BaseModel):
    title: str
    content: str
    source_type: str
    source_ref: str
    model_name: str = config.default_memory_model_name

class MemorySearchRequest(BaseModel):
    query: str
    model_name: str = config.default_memory_model_name
    top_k: int = 5

class MemoryChatRequest(BaseModel):
    message: str
    history: List[List[str]] = []
    model_name: str = config.default_memory_model_name
    top_k: int = 5

class MemoryResetRequest(BaseModel):
    model_name: str = config.default_memory_model_name


# --- API Endpoints ---

@app.get("/api/health")
async def health_check():
    return {"status": "ok"}

@app.get("/api/models/{provider}")
async def get_models(provider: str):
    """
    Get list of available models for a provider (litellm or ollama)
    
    Args:
        provider: Either "litellm" or "ollama"
    
    Returns:
        List of model names
    """
    if provider.lower() not in ["litellm", "ollama"]:
        raise HTTPException(status_code=400, detail="Provider must be 'litellm' or 'ollama'")
    
    try:
        models = await asyncio.to_thread(list_available_models, provider.lower())
        return {"models": models}
    except Exception as e:
        logger.error(f"Error fetching models for {provider}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Analyzers

def _save_uploads_and_analyze(files: List[UploadFile], memorize: bool, model_name: str):
    """Blocking helper: persist uploads to a temp dir and run the file analyzer."""
    tmp_dir = tempfile.mkdtemp()
    try:
        file_objs = []
        for file in files:
            unique_filename = _sanitize_upload_filename(file.filename)
            file_path = os.path.join(tmp_dir, unique_filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            file_objs.append(FileWrapper(file_path))
        return analyze_file(file_objs, memorize, model_name=model_name)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/analyze/file")
async def endpoint_analyze_file(
    files: List[UploadFile] = File(...),
    memorize: bool = Form(False),
    model_name: str = Form(config.default_analyze_model_name)
):
    model_name = _model_or_default(model_name, config.default_analyze_model_name)
    async with api_lock:
        try:
            return await asyncio.to_thread(_save_uploads_and_analyze, files, memorize, model_name)
        except Exception as e:
            logger.error(f"Error analyzing file: {e}")
            raise HTTPException(status_code=500, detail=str(e))


async def _run_url_analyzer(analyzer, req: AnalyzeUrlRequest):
    model_name = _model_or_default(req.model_name, config.default_analyze_model_name)
    async with api_lock:
        try:
            return await asyncio.to_thread(analyzer, req.url, req.memorize, model_name=model_name)
        except Exception as e:
            logger.error(f"Error in {analyzer.__name__}: {e}")
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/youtube")
async def endpoint_analyze_youtube(req: AnalyzeUrlRequest):
    return await _run_url_analyzer(analyze_ytvideo, req)

@app.post("/api/analyze/article")
async def endpoint_analyze_article(req: AnalyzeUrlRequest):
    return await _run_url_analyzer(analyze_article, req)

@app.post("/api/analyze/media")
async def endpoint_analyze_media(req: AnalyzeUrlRequest):
    return await _run_url_analyzer(analyze_media, req)

@app.post("/api/docqa/reset")
async def endpoint_reset():
    async with api_lock:
        await asyncio.to_thread(clearallfiles)
    return {"status": "Database reset"}

@app.post("/api/docqa/ask")
async def endpoint_ask(req: ChatRequest):
    async with api_lock:
        answer = await asyncio.to_thread(ask_query, req.message, req.model_name)
        return {"answer": answer}

@app.post("/api/docqa/ask_stream")
async def endpoint_ask_stream(req: ChatRequest):
    async with api_lock:
        # Retrieval (embedding + search) blocks, so run it off the event loop.
        try:
            response = await asyncio.to_thread(
                prepare_chat_stream,
                question=req.message,
                model_name=req.model_name,
                vector_folder=VECTOR_FOLDER,
                qa_template=qa_template,
                parse_model_name_func=parse_model_name,
            )
        except ChatStreamSetupError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error(f"Error preparing document stream: {e}")
            raise HTTPException(status_code=500, detail=f"Could not start the answer: {e}")

    # StreamingResponse iterates sync generators in a threadpool, so the
    # blocking LLM stream does not stall the event loop.
    return StreamingResponse(
        _guarded_text_stream(response.response_gen, "document Q&A"),
        media_type="text/event-stream",
    )

# Internet Chat
@app.post("/api/chat/internet")
async def endpoint_chat_internet(req: InternetChatRequest):
    # Internet chat does long web/network work and should not block the shared
    # model/index lock used by Document Q&A and Memory Palace.
    async with internet_chat_lock:
        response = await asyncio.to_thread(
            internet_connected_chatbot,
            query=req.message,
            history=req.history,
            model_name=req.model_name,
            max_tokens=req.max_tokens,
            temperature=req.temperature
        )
        return {"response": response}


def _internet_stream_event(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


@app.post("/api/chat/internet_stream")
async def endpoint_chat_internet_stream(req: InternetChatRequest):
    async def stream_events():
        async with internet_chat_lock:
            try:
                yield _internet_stream_event({
                    "type": "status",
                    "message": "Reading your question",
                })

                if query_requires_web_search(req.message):
                    query_lower = req.message.lower()

                    if "weather" in query_lower:
                        yield _internet_stream_event({
                            "type": "status",
                            "message": "Weather integration is disabled; preparing a direct answer",
                        })
                        context_text = get_weather_data(req.message)
                    else:
                        search_query = build_search_query(req.message)
                        yield _internet_stream_event({
                            "type": "status",
                            "message": f"Searching LiteLLM Perplexity for: {search_query}",
                        })
                        sources = await asyncio.to_thread(get_quick_web_sources, search_query, 3)
                        yield _internet_stream_event({
                            "type": "sources",
                            "sources": sources,
                        })
                        yield _internet_stream_event({
                            "type": "status",
                            "message": f"Found {len(sources)} quick sources; drafting from snippets",
                        })
                        context_text = format_quick_web_context(search_query, sources)

                    response = await asyncio.to_thread(
                        answer_with_context,
                        req.message,
                        req.history,
                        req.model_name,
                        req.max_tokens,
                        req.temperature,
                        context_text,
                    )
                else:
                    yield _internet_stream_event({
                        "type": "status",
                        "message": "No web search needed; asking the selected model",
                    })
                    response = await asyncio.to_thread(
                        internet_connected_chatbot,
                        query=req.message,
                        history=req.history,
                        model_name=req.model_name,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                    )

                yield _internet_stream_event({
                    "type": "final",
                    "response": response,
                })
            except Exception as e:
                logger.error(f"Error in internet stream: {e}")
                yield _internet_stream_event({
                    "type": "error",
                    "message": str(e),
                })

    return StreamingResponse(stream_events(), media_type="application/x-ndjson")

# Memory Palace Endpoints
@app.post("/api/memory_palace/save")
async def endpoint_memory_save(req: MemorySaveRequest):
    async with api_lock:
        try:
            result = await asyncio.to_thread(
                save_memory,
                title=req.title,
                content=req.content,
                source_type=req.source_type,
                source_ref=req.source_ref,
                model_name=req.model_name
            )
            return {"status": result}
        except Exception as e:
            logger.error(f"Error saving to memory palace: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/memory_palace/search")
async def endpoint_memory_search(req: MemorySearchRequest):
    # Search doesn't necessarily need the LLM context if it just loads the index and uses it,
    # but VectorIndexRetriever might trigger embedding generation for the query.
    # So we should lock and set context.
    async with api_lock:
        try:
            results = await asyncio.to_thread(
                search_memories,
                query=req.query,
                model_name=req.model_name,
                top_k=req.top_k
            )
            return {"results": results}
        except Exception as e:
            logger.error(f"Error searching memory palace: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/memory_palace/ask_stream")
async def endpoint_memory_ask_stream(req: MemoryChatRequest):
    async with api_lock:
        try:
            response = await asyncio.to_thread(
                prepare_memory_stream,
                message=req.message,
                history=req.history,
                model_name=req.model_name,
                top_k=req.top_k
            )
        except ValueError as e:
            # e.g. "Memory Palace is empty" - a user-correctable state
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error(f"Error preparing memory stream: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    # Stream response outside lock (sync generator runs in a threadpool)
    return StreamingResponse(
        _guarded_text_stream(response.response_gen, "Memory Palace"),
        media_type="text/event-stream",
    )

@app.post("/api/memory_palace/reset")
async def endpoint_memory_reset(req: MemoryResetRequest):
    # Reset deletes files, doesn't need LLM context usually, but we need to know the folder path which depends on model name
    try:
        result = await asyncio.to_thread(reset_memory_palace, req.model_name)
        return {"status": result}
    except Exception as e:
        logger.error(f"Error resetting memory palace: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Knowledge Archive Endpoints (indexed articles - part of Memory Palace superset)

class ArchiveIndexRequest(BaseModel):
    url: str
    model_tier: str = "smart"


class ArchiveSearchRequest(BaseModel):
    query: str
    top_k: int = 10


@app.post("/api/knowledge_archive/index")
async def endpoint_archive_index(req: ArchiveIndexRequest):
    """Index a single article URL to Knowledge Archive."""
    from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
    from helper_functions.knowledge_archive_processor import process_article
    from helper_functions.link_ingestion import LinkIngestionError, scrape_public_article

    db = await asyncio.to_thread(KnowledgeArchiveDB)

    # Check duplicate
    if await asyncio.to_thread(db.url_exists, req.url):
        return {"status": "skipped", "reason": "URL already exists"}

    # Scrape through the SSRF-safe downloader (validates every redirect hop)
    try:
        scraped = await asyncio.to_thread(scrape_public_article, req.url)
    except LinkIngestionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if scraped is None:
        raise HTTPException(status_code=400, detail="Failed to scrape URL")

    min_word_count = getattr(config, "knowledge_archive_min_word_count", 75)
    if scraped.word_count < min_word_count:
        raise HTTPException(status_code=400, detail=f"Content too short ({scraped.word_count} words < {min_word_count})")

    async with api_lock:
        entry = await asyncio.to_thread(process_article, scraped, req.url, model_tier=req.model_tier)
        await asyncio.to_thread(db.add_entry, entry)

    return {
        "status": "success",
        "entry_id": entry.id,
        "title": entry.metadata.title,
        "takeaway_count": entry.metadata.takeaway_count,
        "tags": entry.metadata.tags,
    }


@app.post("/api/knowledge_archive/search")
async def endpoint_archive_search(req: ArchiveSearchRequest):
    """Search Knowledge Archive by semantic similarity."""
    from helper_functions.knowledge_archive_db import KnowledgeArchiveDB

    def _search():
        return KnowledgeArchiveDB().find_similar(req.query, top_k=req.top_k)

    async with api_lock:
        results = await asyncio.to_thread(_search)

    return {
        "results": [
            {
                "id": r.entry.id,
                "title": r.entry.metadata.title,
                "summary": r.entry.summary,
                "takeaways": r.entry.takeaways,
                "tags": r.entry.metadata.tags,
                "url": r.entry.metadata.url,
                "source_domain": r.entry.metadata.source_domain,
                "similarity_score": r.similarity_score,
            }
            for r in results
        ]
    }


@app.get("/api/knowledge_archive/recent/{n}")
def endpoint_archive_list_recent(n: int = 10):
    """List most recently indexed articles (sync def: FastAPI runs it in a threadpool)."""
    from helper_functions.knowledge_archive_db import KnowledgeArchiveDB

    db = KnowledgeArchiveDB()
    entries = db.get_recent(n)

    return {
        "entries": [
            {
                "id": e.id,
                "title": e.metadata.title,
                "url": e.metadata.url,
                "indexed_at": e.metadata.indexed_at.isoformat(),
                "takeaways": e.takeaways,
                "tags": e.metadata.tags,
                "source_domain": e.metadata.source_domain,
                "word_count": e.metadata.word_count,
            }
            for e in entries
        ]
    }


@app.get("/api/knowledge_archive/stats")
def endpoint_archive_stats():
    """Get Knowledge Archive statistics (sync def: FastAPI runs it in a threadpool)."""
    from helper_functions.knowledge_archive_db import KnowledgeArchiveDB

    db = KnowledgeArchiveDB()

    return {
        "total_entries": db.get_entry_count(),
        "by_domain": db.get_domain_stats(),
        "by_tag": db.get_tag_stats(),
    }


# Fun Tools
@app.post("/api/fun/trip")
async def endpoint_trip(req: TripRequest):
    model_name = _model_or_default(req.model_name, config.default_trip_model_name)
    result = await asyncio.to_thread(generate_trip_plan, req.city, req.days, model_name)
    return {"plan": result}

@app.post("/api/fun/cravings")
async def endpoint_cravings(req: CravingRequest):
    if not req.city or not req.city.strip():
        raise HTTPException(status_code=400, detail="Please enter a city.")
    model_name = _model_or_default(req.model_name, config.default_cravings_model_name)
    result = await asyncio.to_thread(craving_satisfier, req.city.strip(), req.cuisine, model_name)
    return {"recommendation": result}

# Image Studio
ALLOWED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}


def _is_within(path: Path, root: Path) -> bool:
    """True when resolved ``path`` is ``root`` or inside it."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_upload_image(img_path: str) -> Path:
    """Resolve an edit source and require it to be an image under the upload dir."""
    upload_root = IMAGE_UPLOAD_DIR.resolve()
    try:
        candidate = Path(img_path)
        if not candidate.is_absolute():
            # Upload responses are repo-relative ("data/uploads/<name>")
            candidate = REPO_DIR / candidate
        resolved = candidate.resolve()
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image path")
    if not _is_within(resolved, upload_root) or resolved.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=403, detail="Image must be uploaded through Image Studio first")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return resolved


def _public_image_path(path: str) -> str:
    """Express a generated image path relative to the repo for /api/files/."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_DIR).as_posix()
    except ValueError:
        return str(path)


@app.post("/api/image/generate")
async def endpoint_image_generate(req: ImageGenRequest):
    final_prompt = req.enhanced_prompt if req.enhanced_prompt and req.enhanced_prompt.strip() else req.prompt
    try:
        img_path = await asyncio.to_thread(tool.run_generate_unified, final_prompt, size=req.size, provider=req.provider)
    except Exception as e:
        logger.error(f"Image generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    return {"image_path": _public_image_path(img_path)}

@app.post("/api/image/edit")
async def endpoint_image_edit(req: ImageEditRequest):
    # The source image must come from /api/image/upload; arbitrary server paths are rejected.
    source_path = _resolve_upload_image(req.img_path)
    final_prompt = req.enhanced_prompt if req.enhanced_prompt and req.enhanced_prompt.strip() else req.prompt
    try:
        edited_path = await asyncio.to_thread(
            tool.run_edit_unified, str(source_path), final_prompt, size=req.size, provider=req.provider
        )
        return {"image_path": _public_image_path(edited_path)}
    except Exception as e:
        logger.error(f"Image edit failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/image/upload")
async def endpoint_image_upload(file: UploadFile = File(...)):
    unique_filename = _sanitize_upload_filename(file.filename)
    if Path(unique_filename).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Please upload a PNG, JPG, GIF, or WEBP image.")

    def _save() -> Path:
        IMAGE_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        file_path = IMAGE_UPLOAD_DIR / unique_filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return file_path

    file_path = await asyncio.to_thread(_save)
    return {"file_path": _public_image_path(str(file_path))}

@app.post("/api/image/enhance")
async def endpoint_enhance(req: PromptEnhanceRequest):
    res = await asyncio.to_thread(tool.prompt_enhancer_unified, req.prompt, req.provider)
    return {"enhanced_prompt": res}

@app.post("/api/image/surprise")
async def endpoint_surprise(req: SurpriseRequest):
    res = await asyncio.to_thread(tool.generate_surprise_prompt_unified, req.provider)
    return {"prompt": res}

@app.get("/api/files/{file_path:path}")
async def serve_file(file_path: str):
    """
    Serve images from allowed directories only.
    Security: resolves the path (symlinks and ..) and requires containment.
    """
    allowed_dirs = [
        GENERATED_IMAGE_DIR.resolve(),
        IMAGE_UPLOAD_DIR.resolve(),
        PLAYGROUND_DIR.resolve(),
    ]

    try:
        candidate = Path(file_path)
        if not candidate.is_absolute():
            candidate = REPO_DIR / candidate
        resolved_path = candidate.resolve()
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid file path")

    if resolved_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=403, detail="File type not allowed")

    if not any(_is_within(resolved_path, allowed_dir) for allowed_dir in allowed_dirs):
        raise HTTPException(status_code=403, detail="Access denied")

    if not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(str(resolved_path))


# Serve Frontend
@app.get("/{full_path:path}")
async def serve_app(full_path: str):
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")

    dist_root = FRONTEND_DIST_DIR.resolve()
    index_path = dist_root / "index.html"

    if full_path:
        try:
            requested = (dist_root / full_path).resolve()
        except (ValueError, OSError):
            raise HTTPException(status_code=404, detail="Not found")
        if not _is_within(requested, dist_root):
            # Traversal attempt (../, absolute paths, symlinks out of dist)
            raise HTTPException(status_code=404, detail="Not found")
        if requested.is_file():
            return FileResponse(str(requested))

    # SPA routes fall back to index.html
    if index_path.is_file():
        return FileResponse(str(index_path))

    raise HTTPException(
        status_code=503,
        detail="Frontend not built. Run 'npm run build' in frontend directory.",
    )

if __name__ == "__main__":
    print("Starting LLM QA Bot on http://0.0.0.0:7860")
    uvicorn.run(app, host="0.0.0.0", port=7860)
