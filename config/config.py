"""
Configuration loader for LLM_QA_Bot.
All model identifiers and settings are loaded from config.yml.
No hardcoded model defaults - everything must be specified in config.yml.
"""
import yaml
import dotenv
import os

# Resolve config directory relative to this module's location
# This ensures imports work regardless of the current working directory
config_dir = os.path.dirname(os.path.abspath(__file__))

# load yaml config
with open(os.path.join(config_dir, "config.yml"), "r") as f:
    # An empty config.yml parses to None; treat it as "no settings" so every
    # .get() below falls back to its safe default instead of crashing.
    config_yaml = yaml.safe_load(f) or {}

# load .env config (if exists)
env_path = os.path.join(config_dir, ".env")
if os.path.exists(env_path):
    config_env = dotenv.dotenv_values(env_path)
else:
    config_env = {}

# API Keys - Gemini
google_api_key = config_yaml.get("google_api_key")
gemini_model_name = config_yaml.get("gemini_model_name")
gemini_thinkingmodel_name = config_yaml.get("gemini_thinkingmodel_name")

# Cohere
cohere_api_key = config_yaml.get("cohere_api_key")
cohere_model_name = config_yaml.get("cohere_model_name")

# Groq - all model names must be specified in config.yml (no hardcoded defaults)
groq_api_key = config_yaml.get("groq_api_key")
groq_model_name = config_yaml.get("groq_model_name")
groq_llama_model_name = config_yaml.get("groq_llama_model_name")
groq_qwen_model_name = config_yaml.get("groq_qwen_model_name")

# LiteLLM Configuration - env override first, then config/.env, then config.yml
litellm_base_url = (
    os.getenv("LITELLM_BASE_URL")
    or config_env.get("LITELLM_BASE_URL")
    or config_yaml.get("litellm_base_url")
)
if not litellm_base_url or str(litellm_base_url).startswith("${"):
    litellm_base_url = "http://localhost:4000"
litellm_api_key = (
    os.getenv("LITELLM_API_KEY")
    or config_env.get("LITELLM_API_KEY")
    or config_yaml.get("litellm_api_key")
)
litellm_fast_llm = config_yaml.get("litellm_fast_llm")
litellm_smart_llm = config_yaml.get("litellm_smart_llm")
litellm_strategic_llm = config_yaml.get("litellm_strategic_llm")
litellm_embedding = config_yaml.get("litellm_embedding")
litellm_default_model = config_yaml.get("litellm_default_model")

# Ollama Configuration - all model names must be specified in config.yml
ollama_base_url = config_yaml.get("ollama_base_url")
ollama_fast_llm = config_yaml.get("ollama_fast_llm")
ollama_smart_llm = config_yaml.get("ollama_smart_llm")
ollama_strategic_llm = config_yaml.get("ollama_strategic_llm")
ollama_embedding = config_yaml.get("ollama_embedding")
ollama_default_model = config_yaml.get("ollama_default_model")


def _model_list(value):
    """Normalize YAML string/list model settings into a clean list."""
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = value
    else:
        return []

    models = []
    for model in candidates:
        if not isinstance(model, str):
            continue
        model = model.strip()
        if model:
            models.append(model)
    return models


# LLM Tier Configuration - controls fallback behavior for tier selection
llm_tiers_config = config_yaml.get("llm_tiers", {})
default_llm_tier = llm_tiers_config.get("default_tier", "smart")
default_analyzers_tier = llm_tiers_config.get("default_analyzers_tier", "fast")
default_analyzers_provider = llm_tiers_config.get("default_analyzers_provider", "litellm")
default_embeddings_tier = llm_tiers_config.get("default_embeddings_tier", "smart")
default_internet_chat_provider = llm_tiers_config.get("default_internet_chat_provider", "litellm")
default_internet_chat_tier = llm_tiers_config.get("default_internet_chat_tier", "smart")
default_parse_fallback_tier = llm_tiers_config.get("default_parse_fallback_tier", "fast")
default_parse_fallback_provider = llm_tiers_config.get("default_parse_fallback_provider", "litellm")
litellm_fast_fallback_models = _model_list(llm_tiers_config.get("litellm_fast_fallback_models"))
litellm_smart_fallback_models = _model_list(llm_tiers_config.get("litellm_smart_fallback_models"))
litellm_strategic_fallback_models = _model_list(llm_tiers_config.get("litellm_strategic_fallback_models"))
litellm_fallback_models = _model_list(llm_tiers_config.get("litellm_fallback_models"))
ollama_fast_fallback_models = _model_list(llm_tiers_config.get("ollama_fast_fallback_models"))
ollama_smart_fallback_models = _model_list(llm_tiers_config.get("ollama_smart_fallback_models"))
ollama_strategic_fallback_models = _model_list(llm_tiers_config.get("ollama_strategic_fallback_models"))
ollama_fallback_models = _model_list(llm_tiers_config.get("ollama_fallback_models"))

# News Curation Pipeline Configuration - controls which tier is used at each stage
news_curation_config = config_yaml.get("news_curation", {})
news_research_tier = news_curation_config.get("research_tier", "fast")
news_synthesis_tier = news_curation_config.get("synthesis_tier", "smart")
news_enhancement_tier = news_curation_config.get("enhancement_tier", "strategic")

# Web Research Configuration
perplexity_search_url = config_yaml.get("perplexity_search_url")
tavily_api_key = config_yaml.get("tavily_api_key")
web_research_default_provider = config_yaml.get("web_research_default_provider", "litellm")
web_research_default_model_name = config_yaml.get("web_research_default_model_name")

# NVIDIA NIM Configuration (for Image Studio)
nvidia_api_key = (
    os.getenv("NVIDIA_NIM_KEY")
    or config_env.get("NVIDIA_NIM_KEY")
    or config_yaml.get("nvidia_api_key")
)
nvidia_base_url = config_yaml.get("nvidia_base_url")
nvidia_image_gen_url = config_yaml.get("nvidia_image_gen_url")
nvidia_vision_model = config_yaml.get("nvidia_vision_model")
nvidia_text_model = config_yaml.get("nvidia_text_model")

# OpenAI Image Generation Configuration - no hardcoded defaults
openai_image_model = config_yaml.get("openai_image_model")
openai_image_enhancement_model = config_yaml.get("openai_image_enhancement_model")
azure_image_api_version = config_yaml.get("azure_image_api_version", "2025-04-01-preview")
image_request_timeout_seconds = config_yaml.get("image_request_timeout_seconds", 180)
# Text LLM used for image prompt enhancement and "surprise me" prompts (via get_client)
image_prompt_provider = config_yaml.get("image_prompt_provider", "litellm")
image_prompt_tier = config_yaml.get("image_prompt_tier", "fast")
image_prompt_model_name = config_yaml.get("image_prompt_model_name")

# Whisper Configuration (for audio transcription)
whisper_model_name = config_yaml.get("whisper_model_name")

# Riva TTS Configuration (for text-to-speech)
# Empty string means use service default voice
riva_tts_voice_name = config_yaml.get("riva_tts_voice_name", "")
riva_grpc_uri = config_yaml.get("riva_grpc_uri", "grpc.nvcf.nvidia.com:443")
riva_tts_function_id = config_yaml.get(
    "riva_tts_function_id", "877104f7-e885-42b9-8de8-f6e4c6303969"
)

# Chatterbox TTS Configuration (GPU-accelerated on-device TTS)
# All settings are required when using Chatterbox TTS - no hardcoded defaults
chatterbox_tts_model_type = config_yaml.get("chatterbox_tts_model_type")  # Required: 'turbo', 'standard', or 'multilingual'
chatterbox_tts_cfg_weight = config_yaml.get("chatterbox_tts_cfg_weight")  # Required: 0.0-1.0 (lower = faster speech)
chatterbox_tts_exaggeration = config_yaml.get("chatterbox_tts_exaggeration")  # Required: 0.0-1.0 (higher = more expressive)
chatterbox_tts_audio_prompt_path = config_yaml.get("chatterbox_tts_audio_prompt_path")
chatterbox_tts_device = config_yaml.get("chatterbox_tts_device")  # Required: 'cuda', 'cpu', or 'macos'
chatterbox_tts_default_voice = config_yaml.get("chatterbox_tts_default_voice")  # Required: fallback voice name

# Newsletter TTS Voice Configuration
newsletter_progress_voice = config_yaml.get("newsletter_progress_voice")
newsletter_progress_voice_randomize = config_yaml.get("newsletter_progress_voice_randomize", False)
newsletter_news_voice = config_yaml.get("newsletter_news_voice")

# Newsletter LLM Tier Configuration
# Options: "fast", "smart", "strategic"
newsletter_progress_llm_tier = config_yaml.get("newsletter_progress_llm_tier", "smart")
newsletter_news_llm_tier = config_yaml.get("newsletter_news_llm_tier", "smart")

# Per-stage newsletter model overrides (None = fall back to tier)
newsletter_models_config = config_yaml.get("newsletter_models", {})
newsletter_model_quote = newsletter_models_config.get("quote")
newsletter_model_lesson = newsletter_models_config.get("lesson")
newsletter_model_progress_voicebot = newsletter_models_config.get("progress_voicebot")
newsletter_model_news_research = newsletter_models_config.get("news_research")
newsletter_model_news_synthesis = newsletter_models_config.get("news_synthesis")
newsletter_model_news_enhancement = newsletter_models_config.get("news_enhancement")
newsletter_model_newsletter_sections = newsletter_models_config.get("newsletter_sections")
newsletter_model_news_voicebot = newsletter_models_config.get("news_voicebot")

# Podcast Configuration
podcast_enabled = config_yaml.get("podcast_enabled", False)
podcast_voice_a = config_yaml.get("podcast_voice_a")
podcast_voice_a_provider = config_yaml.get("podcast_voice_a_provider")
podcast_voice_a_model_name = config_yaml.get("podcast_voice_a_model_name")
podcast_voice_b = config_yaml.get("podcast_voice_b")
podcast_voice_b_provider = config_yaml.get("podcast_voice_b_provider")
podcast_voice_b_model_name = config_yaml.get("podcast_voice_b_model_name")
podcast_target_duration_seconds = config_yaml.get("podcast_target_duration_seconds", 600)
podcast_max_turns = config_yaml.get("podcast_max_turns", 20)
podcast_context_window_turns = config_yaml.get("podcast_context_window_turns", 6)
podcast_max_sentences_per_turn = config_yaml.get("podcast_max_sentences_per_turn", 4)
podcast_overlap_ms = config_yaml.get("podcast_overlap_ms", 100)
podcast_normalization_lufs = config_yaml.get("podcast_normalization_lufs", -16.0)
podcast_background_music_path = config_yaml.get("podcast_background_music_path")
podcast_intro_music_path = config_yaml.get("podcast_intro_music_path")
podcast_outro_music_path = config_yaml.get("podcast_outro_music_path")
podcast_ducking_db = config_yaml.get("podcast_ducking_db", -30)
podcast_tts_cfg_weight = config_yaml.get("podcast_tts_cfg_weight")  # Required for podcast: 0.0-1.0
podcast_tts_exaggeration = config_yaml.get("podcast_tts_exaggeration")  # Required for podcast: 0.0-1.0
podcast_speech_wpm = config_yaml.get("podcast_speech_wpm")  # Required for podcast: words per minute for duration estimation

# Azure Configuration
azure_api_key = config_yaml.get("azure_api_key")
azure_api_base = config_yaml.get("azure_api_base")
azure_chatapi_version = config_yaml.get("azure_chatapi_version")
azure_gpt4_deploymentid = config_yaml.get("azure_gpt4_deploymentid")
azure_embeddingapi_version = config_yaml.get("azure_embeddingapi_version")
azure_embedding_deploymentid = config_yaml.get("azure_embedding_deploymentid")

# Supabase Configuration
supabase_service_role_key = config_yaml.get("supabase_service_role_key")
public_supabase_url = config_yaml.get("public_supabase_url")

# CORS Configuration
# Priority: Environment variables > config.yml > defaults
# Environment variables: ALLOWED_ORIGINS, CORS_ALLOW_ORIGIN_REGEX, ENVIRONMENT
cors_config = config_yaml.get("cors", {})
cors_allowed_origins = os.environ.get("ALLOWED_ORIGINS", cors_config.get("allowed_origins", ""))
cors_allow_origin_regex = os.environ.get("CORS_ALLOW_ORIGIN_REGEX", cors_config.get("allow_origin_regex", ""))
cors_environment = os.environ.get("ENVIRONMENT", cors_config.get("environment", "production"))

# Weather and other services
openweather_api_key = config_yaml.get("openweather_api_key")
pyowm_api_key = config_yaml.get("pyowm_api_key")
pyowm_city_id = config_yaml.get("pyowm_city_id")
pyowm_city_name = config_yaml.get("pyowm_city_name", "Unknown")
pyowm_lat = config_yaml.get("pyowm_lat")
pyowm_lon = config_yaml.get("pyowm_lon")

# Email configuration
yahoo_id = config_yaml.get("yahoo_id")
yahoo_app_password = config_yaml.get("yahoo_app_password")
receiver_email = config_yaml.get("receiver_email", "")

# Telegram Bot Token
telegram_bot_token = config_yaml.get("telegram_bot_token")

# Memory Palace Configuration
memory_palace_config = config_yaml.get("memory_palace", {})
memory_palace_telegram_user_id = memory_palace_config.get("telegram_user_id")
memory_palace_provider = memory_palace_config.get("provider", "litellm")
memory_palace_primary_model = memory_palace_config.get("primary_model", "gpt-5.6-terra")
memory_palace_fallback_model = memory_palace_config.get("fallback_model", "claude-haiku-4-5")
memory_palace_model_tier = memory_palace_config.get("model_tier", "fast")
memory_palace_similarity_threshold = memory_palace_config.get("similarity_threshold", 0.75)
memory_palace_recency_window_days = memory_palace_config.get("recency_window_days", 30)
memory_palace_blend_with_generated = memory_palace_config.get("blend_with_generated", True)
memory_palace_index_folder = memory_palace_config.get("index_folder", "./memory_palace/lessons_index")
memory_palace_context_chars = memory_palace_config.get("context_chars", 24000)
memory_palace_history_turns = memory_palace_config.get("history_turns", 6)

# Supabase memory chat (LLM calls route through get_client; embeddings stay on Azure)
supabase_memory_provider = config_yaml.get("supabase_memory_provider", "litellm")
supabase_memory_tier = config_yaml.get("supabase_memory_tier", "smart")

# Link ingestion configuration (Telegram and CLI)
link_ingestion_config = config_yaml.get("link_ingestion", {})
link_ingestion_max_words = link_ingestion_config.get("max_words", 50000)
link_ingestion_max_download_bytes = link_ingestion_config.get(
    "max_download_bytes", 25 * 1024 * 1024
)
link_ingestion_request_timeout_seconds = link_ingestion_config.get(
    "request_timeout_seconds", 20
)
link_ingestion_analysis_timeout_seconds = link_ingestion_config.get(
    "analysis_timeout_seconds", 900
)
link_ingestion_min_word_count = link_ingestion_config.get("min_word_count", 75)
link_ingestion_chunk_tokens = link_ingestion_config.get("chunk_tokens", 6000)
link_ingestion_chunk_overlap_tokens = link_ingestion_config.get(
    "chunk_overlap_tokens", 300
)
link_ingestion_map_tier = link_ingestion_config.get("map_tier", "fast")
link_ingestion_reduce_tier = link_ingestion_config.get("reduce_tier", "smart")
link_ingestion_preview_ttl_minutes = link_ingestion_config.get(
    "preview_ttl_minutes", 30
)
link_ingestion_max_parallel_requests = link_ingestion_config.get(
    "max_parallel_requests", 6
)

# Knowledge Archive Configuration (indexed articles - part of Memory Palace superset)
knowledge_archive_config = config_yaml.get("knowledge_archive", {})
knowledge_archive_index_folder = knowledge_archive_config.get("index_folder", "./memory_palace/archive_index")
knowledge_archive_default_tier = knowledge_archive_config.get("default_model_tier", "smart")
knowledge_archive_scrape_timeout = knowledge_archive_config.get("scrape_timeout", 30)
knowledge_archive_archive_org_timeout = knowledge_archive_config.get("archive_org_timeout", 15)
knowledge_archive_min_word_count = knowledge_archive_config.get("min_word_count", 75)
knowledge_archive_batch_delay = knowledge_archive_config.get("batch_delay_seconds", 1.0)

# Newsletter auto-ingestion configuration
newsletter_ingestion_config = config_yaml.get("newsletter_ingestion", {})
newsletter_ingestion_enabled = newsletter_ingestion_config.get("enabled", False)
newsletter_ingestion_state_dir = newsletter_ingestion_config.get(
    "state_dir", "./memory_palace/newsletter_ingestion"
)
newsletter_ingestion_log_dir = newsletter_ingestion_config.get(
    "log_dir", "./memory_palace/newsletter_ingestion/logs"
)
newsletter_ingestion_lock_file = newsletter_ingestion_config.get(
    "lock_file",
    "./memory_palace/newsletter_ingestion/newsletter_ingestion.lock",
)
newsletter_ingestion_model_tier = newsletter_ingestion_config.get("model_tier", "smart")
newsletter_ingestion_max_retries = newsletter_ingestion_config.get("max_retries", 3)
newsletter_ingestion_base_retry_delay_seconds = newsletter_ingestion_config.get(
    "base_retry_delay_seconds", 30
)
newsletter_ingestion_run_timeout_minutes = newsletter_ingestion_config.get(
    "run_timeout_minutes", 90
)
newsletter_ingestion_per_source_limit = newsletter_ingestion_config.get(
    "per_source_limit", 20
)
newsletter_ingestion_feed_timeout_seconds = newsletter_ingestion_config.get(
    "feed_timeout_seconds", 20
)
newsletter_ingestion_backfill_count = newsletter_ingestion_config.get("backfill_count", 10)
newsletter_ingestion_max_seen_ids = newsletter_ingestion_config.get("max_seen_ids", 2000)
newsletter_ingestion_telegram_alerts = newsletter_ingestion_config.get(
    "telegram_alerts", True
)
newsletter_ingestion_sources = newsletter_ingestion_config.get("sources", [])

# Default model selectors for API endpoints
# These are loaded from the 'defaults' section in config.yml
defaults_config = config_yaml.get("defaults", {})
default_analyze_model_name = defaults_config.get("analyze_model_name")
default_chat_model_name = defaults_config.get("chat_model_name")
default_internet_chat_model_name = defaults_config.get("internet_chat_model_name")
default_trip_model_name = defaults_config.get("trip_model_name")
default_cravings_model_name = defaults_config.get("cravings_model_name")
default_memory_model_name = defaults_config.get("memory_model_name")
default_image_provider = defaults_config.get("image_provider")

# Research agent configuration
research_agent_tool_calling_hint = config_yaml.get("research_agent_tool_calling_hint")

# Paths
UPLOAD_FOLDER = config_yaml['paths']['UPLOAD_FOLDER']
WEB_SEARCH_FOLDER = config_yaml['paths']['WEB_SEARCH_FOLDER']
SUMMARY_FOLDER = config_yaml['paths']['SUMMARY_FOLDER']
VECTOR_FOLDER = config_yaml['paths']['VECTOR_FOLDER']
MEMORY_PALACE_FOLDER = config_yaml['paths'].get('MEMORY_PALACE_FOLDER')

# Settings
settings_config = config_yaml.get('settings', {})
temperature = settings_config.get('temperature', 0.7)
max_tokens = settings_config.get('max_tokens', 4096)
model_name = settings_config.get('model_name', 'LITELLM_SMART')
num_output = settings_config.get('num_output', 512)
max_chunk_overlap_ratio = settings_config.get('max_chunk_overlap_ratio', 0.1)
max_input_size = settings_config.get('max_input_size', 4096)
context_window = settings_config.get('context_window', 4096)
llm_context_window = settings_config.get('llm_context_window', 128000)
embed_batch_size = settings_config.get('embed_batch_size', 10)
similarity_top_k = settings_config.get('similarity_top_k', 10)
default_chatbot_model = settings_config.get('default_chatbot_model')

# News Researcher Performance Settings
news_researcher_config = config_yaml.get('news_researcher', {})
news_scrape_timeout = news_researcher_config.get('scrape_timeout', 15)
news_connect_timeout = news_researcher_config.get('connect_timeout', 10)
news_search_timeout = news_researcher_config.get('search_timeout', 90)
news_max_retries = news_researcher_config.get('max_retries', 1)
news_max_concurrent_scrapes = news_researcher_config.get('max_concurrent_scrapes', 5)

# Load prompts.yml config
prompts_file_path = os.path.join(config_dir, "prompts.yml")
with open(prompts_file_path, "r") as f:
    prompts_config = yaml.safe_load(f) or {}

# Accessing the templates
sum_template = prompts_config.get("sum_template", "{context_str}\n\n{query_str}")
eg_template = prompts_config.get("eg_template", "{context_str}\n\n{query_str}")
ques_template = prompts_config.get("ques_template", "{context_str}\n\n{query_str}")

system_prompt_content = prompts_config.get("system_prompt_content", "You are a helpful assistant.")
system_prompt = [{
    "role": "system",
    "content": system_prompt_content
}]

example_queries = prompts_config.get('example_queries', [])
example_memorypalacequeries = prompts_config.get('example_memorypalacequeries', [])
example_internetqueries = prompts_config.get('example_internetqueries', [])
example_bhagawatgeetaqueries = prompts_config.get('example_bhagawatgeetaqueries', [])
keywords = prompts_config.get('keywords', [])
