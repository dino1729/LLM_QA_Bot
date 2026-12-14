"""
Content Analyzers for Files, Videos, Articles, and Media
Uses unified LLM client with simple vector store (no LlamaIndex dependency)
"""
from config import config
from helper_functions.llm_client import get_client
from helper_functions.vector_store import (
    SimpleVectorStore, Document, chunk_text, read_documents_from_directory
)
import os
import shutil
import re
import ast
from types import SimpleNamespace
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

try:
    from newspaper import Article
except ImportError:
    Article = None

logging.basicConfig(stream=sys.stdout, level=logging.CRITICAL)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# Configuration
sum_template = config.sum_template
eg_template = config.eg_template
ques_template = config.ques_template

temperature = config.temperature
max_tokens = config.max_tokens
model_name = config.model_name
num_output = config.num_output
max_chunk_overlap_ratio = config.max_chunk_overlap_ratio
max_input_size = config.max_input_size
context_window = config.context_window
keywords = config.keywords

# Set a flag for lite mode: Choose lite mode if you don't want to analyze videos without transcripts
lite_mode = False

# Lazy-initialized LLM client (avoids import-time side effects)
_default_client = None


def _get_default_client():
    """Return the default LLM client, creating it on first use."""
    global _default_client
    if _default_client is None:
        _default_client = get_client(
            provider=config.default_analyzers_provider,
            model_tier=config.default_analyzers_tier,
        )
    return _default_client

example_qs = []
summary = "No Summary available yet"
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


def clearallfiles():
    """Clear all files in upload, vector, and summary folders."""
    for folder in (UPLOAD_FOLDER, VECTOR_FOLDER, SUMMARY_FOLDER):
        if not os.path.exists(folder):
            continue
        for root, dirs, files in os.walk(folder):
            for file in files:
                file_path = os.path.join(root, file)
                os.remove(file_path)


def fileformatvaliditycheck(files):
    """Check if file formats are valid"""
    for file in files:
        file_name = file.name
        ext = file_name.split(".")[-1].lower()
        if ext not in ["pdf", "txt", "docx", "png", "jpg", "jpeg", "mp3"]:
            return False
    return True


def build_index():
    """Build vector index from uploaded documents using SimpleVectorStore"""
    documents = read_documents_from_directory(UPLOAD_FOLDER)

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


def summary_generator():
    """Generate summary from indexed documents"""
    try:
        summary = ask_fromfullcontext(
            "Generate a concise, high-level executive summary of the input context.",
            sum_template
        ).lstrip('\n')
        print(f"Summary generated successfully, length: {len(summary) if summary else 0}")
    except Exception as e:
        print(f"Error occurred while generating summary: {str(e)}")
        summary = "Summary not available"
    return summary


def example_generator():
    """Generate example questions from indexed documents"""
    try:
        llmresponse = ask_fromfullcontext(
            "Generate upto 8 questions. Output must be a valid python literal formatted as a list of lists, where each inner list contains only one question in string format enclosed in double quotes and square braces. It must be compatible for postprocessing with ast.literal_eval",
            eg_template
        ).lstrip('\n')

        # Check if the response is wrapped in a code block
        if llmresponse.startswith("```python") and llmresponse.endswith("```"):
            llmresponse = llmresponse.strip("```python").strip()

        example_qs = ast.literal_eval(llmresponse.rstrip())
    except Exception as e:
        print(f"Error occurred while generating examples: {str(e)}")
        example_qs = example_queries
    return example_qs


def ask_fromfullcontext(question, fullcontext_template):
    """Query the full document context with a question using direct LLM call"""
    full_text_path = os.path.join(SUMMARY_FOLDER, "full_text.txt")
    if not os.path.exists(full_text_path):
        return "No documents indexed yet."

    with open(full_text_path, "r") as f:
        context = f.read()

    # Truncate context to stay within model context limits
    if max_input_size and len(context) > max_input_size:
        context = context[:max_input_size]

    # Format the prompt template with context and question
    prompt = fullcontext_template.format(context_str=context, query_str=question)

    # Direct LLM call instead of LlamaIndex query engine
    response = _get_default_client().chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens
    )

    return response if response else ""


# ========== YouTube Video Analysis ==========

def extract_video_id(url):
    """Extract video ID from YouTube URL"""
    match = re.search(r"youtu\.be\/(.+)", url)
    if match:
        return match.group(1)
    if "youtube.com" in url:
        return url.split("v=")[1].split("&")[0]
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


def process_video(url, memorize, lite_mode):
    """Process YouTube video - extract transcript or download video"""
    video_id = extract_video_id(url)
    video_title = get_video_title(url, video_id)

    if transcript_extractor(video_id):
        build_index()
        summary = summary_generator()
        example_queries = example_generator()
        return "Youtube transcript downloaded and Index built successfully!", summary, example_queries, video_title
    else:
        if not lite_mode:
            try:
                video_downloader(url)
                build_index()
                summary = summary_generator()
                example_queries = example_generator()
                return "Youtube video downloaded and Index built successfully!", summary, example_queries, video_title
            except Exception as e:
                return f"Failed to download video: {str(e)}", None, None, video_title
        else:
            return "Youtube transcripts do not exist for this video!", None, None, None


def analyze_ytvideo(url, memorize, lite_mode=False, model_name="LITELLM"):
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
    message, summary, example_queries, video_title = process_video(url, memorize, lite_mode)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            memory_status = save_memory(
                title=video_title,
                content=summary,
                source_type="video",
                source_ref=url,
                model_name=model_name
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


def process_files(files, memorize):
    """Process uploaded files"""
    file_format_validity = fileformatvaliditycheck(files)
    if not file_format_validity:
        return "Please upload documents in pdf/txt/docx/png/jpg/jpeg format only.", None, None, None

    uploaded_filenames = savetodisk(files)
    file_title = uploaded_filenames[-1] if uploaded_filenames else "Unknown"

    build_index()
    summary = summary_generator()
    example_queries = example_generator()

    return "Files uploaded and Index built successfully!", summary, example_queries, file_title


def analyze_file(files, memorize, model_name="LITELLM"):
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
    message, summary, example_queries, file_title = process_files(files, memorize)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            # For files, source_ref is the filename of the last processed file
            memory_status = save_memory(
                title=file_title,
                content=summary,
                source_type="file",
                source_ref=file_title,
                model_name=model_name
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

def download_and_parse_article(url):
    """Download and parse article using newspaper3k"""
    if Article is None:
        print("newspaper3k is not installed. Skipping newspaper article parsing.")
        return None
    article = Article(url)
    try:
        article.download()
        article.parse()
        if len(article.text.split()) < 75:
            raise Exception("Article is too short. Probably the article is behind a paywall.")
        return article
    except Exception as e:
        print(f"Failed to download and parse article from URL using newspaper package: {url}. Error: {str(e)}")
        return None


def alternative_article_download(url):
    """Alternative article download using BeautifulSoup"""
    try:
        req = requests.get(url)
        soup = BeautifulSoup(req.content, 'html.parser')
        return soup.get_text()
    except Exception as e:
        print(f"Failed to download article using beautifulsoup method from URL: {url}. Error: {str(e)}")
        return None


def save_article_text(text):
    """Save article text to file"""
    with open(os.path.join(UPLOAD_FOLDER, "article.txt"), 'w') as f:
        f.write(text)


def process_article(url, memorize):
    """Process article from URL"""
    article = download_and_parse_article(url)
    if not article:
        article_text = alternative_article_download(url)
        if not article_text:
            return "Failed to download and parse article. Please check the URL and try again.", None, None, None
        else:
            save_article_text(article_text)
            article_title = "Unknown"
    else:
        save_article_text(article.text)
        article_title = article.title

    build_index()
    summary = summary_generator()
    example_queries = example_generator()

    return "Article downloaded and Index built successfully!", summary, example_queries, article_title


def analyze_article(url, memorize, model_name="LITELLM"):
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
    message, summary, example_queries, article_title = process_article(url, memorize)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            # Route articles to Knowledge Archive (indexed articles)
            from helper_functions.knowledge_archive_db import KnowledgeArchiveDB
            from helper_functions.knowledge_archive_scraper import scrape_article
            from helper_functions.knowledge_archive_processor import process_article as process_archive

            db = KnowledgeArchiveDB()

            if db.url_exists(url):
                memory_status = "Already in Knowledge Archive (skipped)"
            else:
                scraped = scrape_article(url)
                min_word_count = 75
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
                        model_name=model_name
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
    model = whisper.load_model("base")
    return model.transcribe(os.path.join(UPLOAD_FOLDER, "audio.mp3"))


def save_transcript(text):
    """Save transcript to file"""
    with open(os.path.join(UPLOAD_FOLDER, "media_transcript.txt"), "w") as f:
        f.write(text)


def process_media(url, memorize):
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
        return "Failed to transcribe media. Please install Whisper and try again.", None, None, None
    save_transcript(media_text["text"])
    os.remove(os.path.join(UPLOAD_FOLDER, "audio.mp3"))

    build_index()
    summary = summary_generator()
    example_queries = example_generator()

    return "Media downloaded and Index built successfully!", summary, example_queries, media_title


def analyze_media(url, memorize, model_name="LITELLM"):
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

    message, summary, example_queries, media_title = process_media(url, memorize)

    memory_status = "Memory upload skipped"
    if memorize and summary:
        try:
            memory_status = save_memory(
                title=media_title,
                content=summary,
                source_type="media",
                source_ref=url,
                model_name=model_name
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
