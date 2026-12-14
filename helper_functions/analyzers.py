"""
Content Analyzers for Files, Videos, Articles, and Media
Uses unified LLM client with simple vector store (no LlamaIndex dependency)
"""
from config import config
from helper_functions.chat_generation import parse_model_name
from helper_functions.llm_client import get_client
from helper_functions.vector_store import (
    SimpleVectorStore, Document, chunk_text, read_documents_from_directory
)
import os
import shutil
import re
import ast
from functools import lru_cache
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
import requests
import logging
import sys
from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi
from helper_functions.memory_palace_local import save_memory

try:
    import whisper
except ImportError:
    whisper = SimpleNamespace(load_model=None)

try:
    import wget
except ImportError:
    wget = SimpleNamespace(download=None)

try:
    import yt_dlp
except ImportError:
    yt_dlp = SimpleNamespace(YoutubeDL=None)

try:
    from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_audio
except ImportError:
    ffmpeg_extract_audio = None

logging.basicConfig(stream=sys.stdout, level=logging.CRITICAL)
logger = logging.getLogger(__name__)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# Configuration
sum_template = config.sum_template
eg_template = config.eg_template
ques_template = config.ques_template

temperature = config.temperature
max_tokens = config.max_tokens

# File types the document index can read as text.
TEXT_DOCUMENT_EXTENSIONS = {"pdf", "txt", "docx", "md", "csv"}
# Audio uploads are transcribed with Whisper before indexing.
AUDIO_UPLOAD_EXTENSIONS = {"mp3", "m4a", "wav"}
SUPPORTED_UPLOAD_EXTENSIONS = TEXT_DOCUMENT_EXTENSIONS | AUDIO_UPLOAD_EXTENSIONS

# Tokens reserved for the prompt template and question on top of the document
# context when sizing full-context requests.
_PROMPT_OVERHEAD_TOKENS = 1024

# Lazy-initialized LLM client (avoids import-time side effects)
_default_client = None


def _get_default_client():
    """Return the default LLM client, creating it on first use.

    This client also owns the embedding model for the document index, so both
    build_index() and Document Q&A retrieval must embed through it.
    """
    global _default_client
    if _default_client is None:
        _default_client = get_client(
            provider=config.default_analyzers_provider,
            model_tier=config.default_analyzers_tier,
        )
    return _default_client


def _get_chat_client(model_name=None):
    """Return a chat client for the user-selected model, or the default client."""
    if not model_name:
        return _get_default_client()
    provider, tier, actual_model = parse_model_name(model_name)
    return get_client(provider=provider, model_tier=tier, model_name=actual_model)


def _memory_model_name(model_name):
    """Model selector used to pick the Memory Palace provider for a save."""
    return model_name or getattr(config, "default_memory_model_name", None) or "LITELLM"


example_queries = config.example_queries

UPLOAD_FOLDER = config.UPLOAD_FOLDER
SUMMARY_FOLDER = config.SUMMARY_FOLDER
VECTOR_FOLDER = config.VECTOR_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
if not os.path.exists(SUMMARY_FOLDER):
    os.makedirs(SUMMARY_FOLDER)
if not os.path.exists(VECTOR_FOLDER):
    os.makedirs(VECTOR_FOLDER)


def _remove_files_in(folder, recursive):
    if not os.path.isdir(folder):
        return
    if recursive:
        for root, _dirs, files in os.walk(folder):
            for file in files:
                os.remove(os.path.join(root, file))
        return
    for entry in os.listdir(folder):
        path = os.path.join(folder, entry)
        if os.path.isfile(path) or os.path.islink(path):
            os.remove(path)


def clearallfiles():
    """Clear the files the analyzers own.

    UPLOAD_FOLDER is shared with other features (for example Image Studio keeps
    uploads in a subdirectory), so only its top-level files are removed. The
    vector and summary folders belong to the analyzers and are cleared fully.
    """
    _remove_files_in(UPLOAD_FOLDER, recursive=False)
    for folder in (VECTOR_FOLDER, SUMMARY_FOLDER):
        _remove_files_in(folder, recursive=True)


def _file_extension(file_name):
    return os.path.splitext(str(file_name))[1].lstrip(".").lower()


def fileformatvaliditycheck(files):
    """Check that every upload is a readable document or a transcribable audio file."""
    return all(_file_extension(file.name) in SUPPORTED_UPLOAD_EXTENSIONS for file in files)


def _read_text_documents():
    """Read uploaded documents, skipping anything that is not a text document.

    Binary leftovers (audio, video, images) must never be embedded as text.
    """
    documents = read_documents_from_directory(UPLOAD_FOLDER)
    kept = []
    for doc in documents:
        file_name = (getattr(doc, "metadata", None) or {}).get("filename")
        if file_name and _file_extension(file_name) not in TEXT_DOCUMENT_EXTENSIONS:
            logging.getLogger(__name__).warning("Skipping non-text file in index build: %s", file_name)
            continue
        kept.append(doc)
    return kept


def build_index():
    """Build vector index from uploaded documents using SimpleVectorStore.

    Embeddings always come from the default analyzers client so that queries
    (see helper_functions.chat_stream) embed with the same model.
    """
    documents = _read_text_documents()

    # Chunk documents for vector search
    chunked_docs = []
    for doc in documents:
        chunks = chunk_text(doc.text, chunk_size=1024, overlap=200)
        for i, chunk in enumerate(chunks):
            chunked_docs.append(Document(
                text=chunk,
                metadata={**doc.metadata, "chunk_index": i}
            ))

    # Purge existing vector store to avoid stale vectors from previous uploads
    for f in os.listdir(VECTOR_FOLDER):
        os.remove(os.path.join(VECTOR_FOLDER, f))

    # Build vector store with embeddings
    client = _get_default_client()
    SimpleVectorStore.from_documents(
        chunked_docs,
        persist_dir=VECTOR_FOLDER,
        embed_fn=client.get_embedding,
        embed_batch_fn=client.get_embeddings,
    )

    # Save raw text for full-context operations (summaries, examples)
    all_text = "\n\n".join(doc.text for doc in documents)
    with open(os.path.join(SUMMARY_FOLDER, "full_text.txt"), "w") as f:
        f.write(all_text)


def summary_generator(model_name=None):
    """Generate summary from indexed documents"""
    try:
        summary = ask_fromfullcontext(
            "Generate a concise, high-level executive summary of the input context.",
            sum_template,
            model_name=model_name,
        ).lstrip('\n')
        print(f"Summary generated successfully, length: {len(summary) if summary else 0}")
    except Exception as e:
        print(f"Error occurred while generating summary: {str(e)}")
        summary = "Summary not available"
    return summary


def _strip_code_fence(text):
    """Remove a surrounding ``` or ```python fence, if present."""
    match = re.match(r"^```(?:python|py)?\s*(.*?)\s*```$", text.strip(), re.DOTALL)
    return match.group(1) if match else text


def example_generator(model_name=None):
    """Generate example questions from indexed documents"""
    try:
        llmresponse = ask_fromfullcontext(
            "Generate upto 8 questions. Output must be a valid python literal formatted as a list of lists, where each inner list contains only one question in string format enclosed in double quotes and square braces. It must be compatible for postprocessing with ast.literal_eval",
            eg_template,
            model_name=model_name,
        ).lstrip('\n')

        example_qs = ast.literal_eval(_strip_code_fence(llmresponse).strip())
    except Exception as e:
        print(f"Error occurred while generating examples: {str(e)}")
        example_qs = example_queries
    return example_qs


@lru_cache(maxsize=1)
def _get_token_encoder():
    """Return a tiktoken encoder, or None when tiktoken is unavailable."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _context_token_budget():
    """Tokens available for document context after output and prompt overhead."""
    try:
        window = int(getattr(config, "llm_context_window", 128000) or 128000)
    except (TypeError, ValueError):
        window = 128000
    try:
        reserved_output = int(max_tokens or 0)
    except (TypeError, ValueError):
        reserved_output = 0
    return max(window - reserved_output - _PROMPT_OVERHEAD_TOKENS, 1024)


def truncate_to_token_budget(text, budget):
    """Truncate text to at most ``budget`` tokens (about 4 chars/token without tiktoken)."""
    encoder = _get_token_encoder()
    if encoder is None:
        max_chars = budget * 4
        return text if len(text) <= max_chars else text[:max_chars]
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= budget:
        return text
    return encoder.decode(tokens[:budget])


def ask_fromfullcontext(question, fullcontext_template, model_name=None):
    """Query the full document context with a question using direct LLM call"""
    full_text_path = os.path.join(SUMMARY_FOLDER, "full_text.txt")
    if not os.path.exists(full_text_path):
        return "No documents indexed yet."

    with open(full_text_path, "r") as f:
        context = f.read()

    # Keep the context inside the model window, leaving room for the answer
    context = truncate_to_token_budget(context, _context_token_budget())

    # Format the prompt template with context and question
    prompt = fullcontext_template.format(context_str=context, query_str=question)

    # Direct LLM call instead of LlamaIndex query engine
    response = _get_chat_client(model_name).chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens
    )

    return response if response else ""


# ========== YouTube Video Analysis ==========

_YOUTUBE_PATH_PREFIXES = ("shorts", "live", "embed", "v", "e")


def extract_video_id(url):
    """Extract the video ID from a YouTube URL; return the input when none is found.

    Handles youtu.be/ID?si=..., youtube.com/watch?v=ID&..., and
    youtube.com/{shorts,live,embed,v}/ID.
    """
    if not url:
        return url
    candidate = url.strip()
    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    if host == "youtu.be" or host.endswith(".youtu.be"):
        return path_parts[0] if path_parts else url

    if host == "youtube.com" or host.endswith(".youtube.com") or host.endswith("youtube-nocookie.com"):
        video_ids = parse_qs(parsed.query).get("v")
        if video_ids and video_ids[0]:
            return video_ids[0]
        if len(path_parts) >= 2 and path_parts[0] in _YOUTUBE_PATH_PREFIXES:
            return path_parts[1]

    return url


def get_video_title(url, video_id):
    """Get YouTube video title"""
    if getattr(yt_dlp, "YoutubeDL", None) is None:
        return video_id
    try:
        with yt_dlp.YoutubeDL() as ydl:
            info = ydl.extract_info(url, download=False)
            return info.get('title', video_id)
    except Exception as e:
        print(f"Error occurred while getting video title: {str(e)}")
        return video_id


def transcript_extractor(video_id):
    """Extract transcript from YouTube video"""
    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id, languages=['en-IN', 'en'])
        snippets = getattr(transcript, "snippets", transcript)
        transcript_text = " ".join(snippet.text for snippet in snippets)
        with open(os.path.join(UPLOAD_FOLDER, "transcript.txt"), "w") as f:
            f.write(transcript_text)
        return True
    except Exception as e:
        print(f"Error occurred while downloading transcripts: {str(e)}")
        return False


def video_downloader(url):
    """Download YouTube video"""
    if getattr(yt_dlp, "YoutubeDL", None) is None:
        raise ImportError("yt-dlp package is not installed")
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': os.path.join(UPLOAD_FOLDER, 'video.mp4')
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


def process_video(url, memorize, model_name=None):
    """Process YouTube video - use the transcript, or download and transcribe the audio"""
    video_id = extract_video_id(url)
    video_title = get_video_title(url, video_id)

    if transcript_extractor(video_id):
        build_index()
        summary = summary_generator(model_name)
        example_queries = example_generator(model_name)
        return "Youtube transcript downloaded and Index built successfully!", summary, example_queries, video_title

    try:
        video_downloader(url)
        # Index a Whisper transcript of the audio, never the video bytes.
        transcribe_media_file("video.mp4", "video_transcript.txt")
    except Exception as e:
        _cleanup_media_files()
        return f"Failed to download or transcribe video: {str(e)}", None, None, video_title

    build_index()
    summary = summary_generator(model_name)
    example_queries = example_generator(model_name)
    return "Youtube video downloaded, transcribed, and Index built successfully!", summary, example_queries, video_title


def analyze_ytvideo(url, memorize, model_name=None):
    """
    Analyze YouTube video
    """
    clearallfiles()
    if not url or ("youtube.com" not in url and "youtu.be" not in url):
        return {
            "message": "Please enter a valid Youtube URL",
            "summary": None,
            "example_queries": None,
            "video_title": None,
            "video_memoryupload_status": "Memory upload skipped"
        }
    message, summary, example_queries, video_title = process_video(url, memorize, model_name)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            memory_status = save_memory(
                title=video_title,
                content=summary,
                source_type="video",
                source_ref=url,
                model_name=_memory_model_name(model_name)
            )
        except Exception as e:
            print(f"Memory Palace save failed: {e}")
            memory_status = f"Memory upload failed: {e}"

    results = {
        "message": message,
        "summary": summary,
        "example_queries": example_queries,
        "video_title": video_title,
        "video_memoryupload_status": memory_status
    }
    return results


# ========== File Analysis ==========

def savetodisk(files):
    """Save uploaded files to disk"""
    filenames = []
    for file in files:
        filename_with_path = file.name
        file_name = os.path.basename(filename_with_path)
        filenames.append(file_name)
        with open(filename_with_path, 'rb') as f:
            with open(os.path.join(UPLOAD_FOLDER, file_name), 'wb') as f1:
                shutil.copyfileobj(f, f1)
    return filenames


def process_files(files, memorize, model_name=None):
    """Process uploaded files"""
    file_format_validity = fileformatvaliditycheck(files)
    if not file_format_validity:
        allowed = "/".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        return f"Please upload documents in {allowed} format only.", None, None, None

    uploaded_filenames = savetodisk(files)
    file_title = uploaded_filenames[-1] if uploaded_filenames else "Unknown"

    # Audio uploads are transcribed so the index only ever sees text.
    for file_name in uploaded_filenames:
        if _file_extension(file_name) in AUDIO_UPLOAD_EXTENSIONS:
            try:
                transcribe_media_file(file_name, f"{os.path.splitext(file_name)[0]}_transcript.txt")
            except Exception as e:
                _cleanup_media_files()
                return f"Failed to transcribe {file_name}: {str(e)}", None, None, file_title

    build_index()
    summary = summary_generator(model_name)
    example_queries = example_generator(model_name)

    return "Files uploaded and Index built successfully!", summary, example_queries, file_title


def analyze_file(files, memorize, model_name=None):
    """
    Analyze uploaded files
    """
    clearallfiles()
    if not files:
        return {
            "message": "Please upload a file before proceeding",
            "summary": None,
            "example_queries": None,
            "file_title": None,
            "file_memoryupload_status": "Memory upload skipped"
        }
    message, summary, example_queries, file_title = process_files(files, memorize, model_name)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            # For files, source_ref is the filename of the last processed file
            memory_status = save_memory(
                title=file_title,
                content=summary,
                source_type="file",
                source_ref=file_title,
                model_name=_memory_model_name(model_name)
            )
        except Exception as e:
            print(f"Memory Palace save failed: {e}")
            memory_status = f"Memory upload failed: {e}"

    results = {
        "message": message,
        "summary": summary,
        "example_queries": example_queries,
        "file_title": file_title,
        "file_memoryupload_status": memory_status
    }
    return results


# ========== Article Analysis ==========

def fetch_article(url):
    """Fetch and parse an article through the SSRF-safe link ingestion downloader.

    Every redirect hop is validated against private networks and the download
    is size capped. Returns ScrapedContent, or None when the page is unusable.
    """
    from helper_functions.link_ingestion import LinkIngestionError, scrape_public_article

    try:
        return scrape_public_article(url)
    except LinkIngestionError as e:
        logger.warning("Article fetch rejected for %s: %s", url, e)
        return None
    except Exception as e:
        logger.warning("Article fetch failed for %s: %s", url, e)
        return None


def save_article_text(text):
    """Save article text to file"""
    with open(os.path.join(UPLOAD_FOLDER, "article.txt"), 'w') as f:
        f.write(text)


def process_article(url, memorize, model_name=None):
    """Process article from URL"""
    article = fetch_article(url)
    min_words = getattr(config, "knowledge_archive_min_word_count", 75)
    if not article or not article.content or article.word_count < min_words:
        return "Failed to download and parse article. Please check the URL and try again.", None, None, None
    save_article_text(article.content)
    article_title = article.title or "Unknown"

    build_index()
    summary = summary_generator(model_name)
    example_queries = example_generator(model_name)

    return "Article downloaded and Index built successfully!", summary, example_queries, article_title


def analyze_article(url, memorize, model_name=None):
    """
    Analyze article from URL.

    When memorize=True, routes to Knowledge Archive (indexed articles)
    instead of Memory Palace (user lessons).
    """
    clearallfiles()
    if not url:
        return {
            "message": "Please enter a valid URL",
            "summary": None,
            "example_queries": None,
            "article_title": None,
            "article_memoryupload_status": "Memory upload skipped"
        }
    message, summary, example_queries, article_title = process_article(url, memorize, model_name)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            # Route articles to Knowledge Archive (indexed articles)
            from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
            from helper_functions.knowledge_archive_processor import process_article as process_archive

            db = KnowledgeArchiveDB()

            if db.url_exists(url):
                memory_status = "Already in Knowledge Archive (skipped)"
            else:
                scraped = fetch_article(url)
                min_word_count = getattr(config, "knowledge_archive_min_word_count", 75)
                if scraped and scraped.word_count >= min_word_count:
                    entry = process_archive(scraped, url)
                    db.add_entry(entry)
                    tags_str = ", ".join(entry.metadata.tags) if entry.metadata.tags else "none"
                    memory_status = f"Saved to Knowledge Archive (tags: {tags_str})"
                else:
                    # Fallback to original Memory Palace for short content
                    memory_status = save_memory(
                        title=article_title,
                        content=summary,
                        source_type="article",
                        source_ref=url,
                        model_name=_memory_model_name(model_name)
                    )
        except Exception as e:
            print(f"Knowledge Archive save failed: {e}")
            memory_status = f"Knowledge Archive failed: {e}"

    results = {
        "message": message,
        "summary": summary,
        "example_queries": example_queries,
        "article_title": article_title,
        "article_memoryupload_status": memory_status
    }
    return results


# ========== Media Analysis ==========

def extract_media_url_from_overcast(url):
    """Extract media URL from Overcast podcast player"""
    req = requests.get(url)
    soup = BeautifulSoup(req.content, 'html.parser')
    audio_tag = soup.find('audio')
    if audio_tag is None:
        raise ValueError("No audio tag found in Overcast page")
    if 'src' in audio_tag.attrs:
        return audio_tag['src']
    source_tag = audio_tag.find('source')
    if source_tag and 'src' in source_tag.attrs:
        return source_tag['src']
    raise ValueError("No audio source found in Overcast page")


def download_media_file(url):
    """Download media file"""
    if getattr(wget, "download", None) is None:
        raise ImportError("wget package is not installed")
    return wget.download(url, UPLOAD_FOLDER)


def rename_and_extract_audio(file_name):
    """Rename and extract audio from media file"""
    ext = file_name.split(".")[-1].lower()
    if ext in ["m4a", "mp3", "wav"]:
        os.rename(os.path.join(UPLOAD_FOLDER, file_name), os.path.join(UPLOAD_FOLDER, "audio.mp3"))
    elif ext in ["mp4", "mkv"]:
        if ffmpeg_extract_audio is None:
            raise ImportError("moviepy is not installed")
        os.rename(os.path.join(UPLOAD_FOLDER, file_name), os.path.join(UPLOAD_FOLDER, "video.mp4"))
        ffmpeg_extract_audio(os.path.join(UPLOAD_FOLDER, "video.mp4"), os.path.join(UPLOAD_FOLDER, "audio.mp3"))
        os.remove(os.path.join(UPLOAD_FOLDER, "video.mp4"))
    else:
        raise Exception("Invalid media file format")


def transcribe_audio_with_whisper():
    """Transcribe audio using Whisper"""
    if getattr(whisper, "load_model", None) is None:
        raise ImportError("openai-whisper is not installed")
    model = whisper.load_model(getattr(config, "whisper_model_name", None) or "base")
    return model.transcribe(os.path.join(UPLOAD_FOLDER, "audio.mp3"))


def save_transcript(text, file_name="media_transcript.txt"):
    """Save transcript to file"""
    with open(os.path.join(UPLOAD_FOLDER, file_name), "w") as f:
        f.write(text)


def _cleanup_media_files():
    """Remove intermediate audio/video files so they are never indexed."""
    for name in ("audio.mp3", "video.mp4"):
        path = os.path.join(UPLOAD_FOLDER, name)
        if os.path.exists(path):
            os.remove(path)


def transcribe_media_file(file_name, transcript_name="media_transcript.txt"):
    """Extract audio from a file in UPLOAD_FOLDER, transcribe it, and save the text.

    The source media and intermediate audio are removed afterwards.
    """
    rename_and_extract_audio(file_name)
    try:
        media_text = transcribe_audio_with_whisper()
        save_transcript(media_text["text"], transcript_name)
    finally:
        _cleanup_media_files()


def process_media(url, memorize, model_name=None):
    """Process media file (audio/video) from URL"""
    try:
        if "overcast.fm" in url:
            url = extract_media_url_from_overcast(url)
        file_name_with_path = download_media_file(url)
        media_title = os.path.basename(file_name_with_path)
        rename_and_extract_audio(media_title)
    except Exception as e:
        print(f"Failed to download media using wget from URL: {url}. Error: {str(e)}")
        return "Failed to download media. Please check the URL and try again.", None, None, None

    try:
        media_text = transcribe_audio_with_whisper()
    except Exception as e:
        print(f"Failed to transcribe media with Whisper. Error: {str(e)}")
        _cleanup_media_files()
        return "Failed to transcribe media. Please install Whisper and try again.", None, None, None
    save_transcript(media_text["text"])
    _cleanup_media_files()

    build_index()
    summary = summary_generator(model_name)
    example_queries = example_generator(model_name)

    return "Media downloaded and Index built successfully!", summary, example_queries, media_title


def analyze_media(url, memorize, model_name=None):
    """
    Analyze media from URL
    """
    clearallfiles()
    if not url:
        return {
            "message": "Please enter a valid media URL",
            "summary": None,
            "example_queries": None,
            "media_title": None,
            "media_memoryupload_status": "Memory upload skipped"
        }

    message, summary, example_queries, media_title = process_media(url, memorize, model_name)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            memory_status = save_memory(
                title=media_title,
                content=summary,
                source_type="media",
                source_ref=url,
                model_name=_memory_model_name(model_name)
            )
        except Exception as e:
            print(f"Memory Palace save failed: {e}")
            memory_status = f"Memory upload failed: {e}"

    results = {
        "message": message,
        "summary": summary,
        "example_queries": example_queries,
        "media_title": media_title,
        "media_memoryupload_status": memory_status
    }

    return results
