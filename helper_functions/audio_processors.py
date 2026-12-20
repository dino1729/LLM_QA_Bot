import os
import re
import logging
import time
import signal
from contextlib import contextmanager
from typing import Any
import soundfile as sf
import numpy as np
from config import config

# Configure logging
logger = logging.getLogger(__name__)

# NVIDIA Magpie TTS limits
# Note: The TTS service internally expands text, so we use conservative limits
# Actual limit is 2000, but we use 1200 to leave buffer for internal expansion
MAX_CHARS_PER_REQUEST = 1200
MAX_CHARS_PER_SENTENCE = 350

# Try to import NVIDIA Riva client
try:
    import riva.client as riva
    import grpc
    RIVA_AVAILABLE = True
except ImportError:
    print("WARNING: nvidia-riva-client is not installed. Audio features will be limited.")
    print("Install with: pip install nvidia-riva-client")
    RIVA_AVAILABLE = False
    riva = None
    grpc = None

# Get NVIDIA API key from config.yml or environment variable (config takes precedence)
nvidia_api_key = config.nvidia_api_key if hasattr(config, 'nvidia_api_key') and config.nvidia_api_key else os.getenv('NVIDIA_NIM_API_KEY')

# NVIDIA cloud Riva endpoint and Magpie TTS Multilingual function, overridable via config
RIVA_GRPC_URI = getattr(config, "riva_grpc_uri", None) or "grpc.nvcf.nvidia.com:443"
RIVA_TTS_FUNCTION_ID = getattr(config, "riva_tts_function_id", None) or "877104f7-e885-42b9-8de8-f6e4c6303969"

# Initialize NVIDIA Riva services if available
tts_service = None

if RIVA_AVAILABLE and nvidia_api_key:
    try:
        # TTS (Text to Speech) - Magpie TTS Multilingual
        tts_auth = riva.Auth(
            uri=RIVA_GRPC_URI,
            use_ssl=True,
            metadata_args=[
                ['function-id', RIVA_TTS_FUNCTION_ID],
                ['authorization', f'Bearer {nvidia_api_key}']
            ]
        )
        tts_service = riva.SpeechSynthesisService(tts_auth)
        print("✓ NVIDIA Riva services initialized successfully")
    except Exception as e:
        print(f"WARNING: Failed to initialize NVIDIA Riva services: {e}")
        RIVA_AVAILABLE = False
elif not nvidia_api_key:
    print("WARNING: nvidia_api_key not found in config.yml or NVIDIA_NIM_API_KEY environment variable")
    RIVA_AVAILABLE = False

# Riva TTS voice name - configured via config.yml (riva_tts_voice_name)
# NOTE: NVIDIA's cloud-hosted Magpie TTS service does not currently support custom voice names.
# Setting to empty/None lets the service use its default voice.
# If NVIDIA adds voice support in the future, configure via config.yml riva_tts_voice_name key.
def get_riva_voice_name():
    """Get the configured Riva TTS voice name from config, or None for default."""
    voice = config.riva_tts_voice_name if hasattr(config, 'riva_tts_voice_name') else ""
    return voice if voice else None


class TimeoutException(Exception):
    """Custom exception for timeout"""
    pass


@contextmanager
def time_limit(seconds):
    """
    Context manager for setting a timeout on a block of code.
    Note: Only works on Unix-based systems.
    """
    def signal_handler(signum, frame):
        raise TimeoutException("Operation timed out")
    
    # Set the signal handler
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)  # Disable the alarm

def chunk_text_for_tts(text, max_sentence_length=MAX_CHARS_PER_SENTENCE, max_chunk_length=MAX_CHARS_PER_REQUEST):
    """
    Split text into chunks suitable for NVIDIA Magpie TTS.
    
    NVIDIA Magpie TTS has two limits:
    - Max 2000 characters total per request
    - Max 400 characters per sentence
    
    This function:
    1. Splits text into sentences
    2. Breaks long sentences at punctuation/word boundaries
    3. Groups sentences into chunks up to max_chunk_length
    
    Returns:
        List of text chunks, each suitable for a single TTS request
    """
    if not text or len(text.strip()) == 0:
        logger.warning("Empty text provided for TTS chunking")
        return []
    
    logger.debug(f"Chunking text of {len(text)} characters for TTS")
    
    # Split into sentences using regex
    # Handles: periods, question marks, exclamation points, semicolons
    sentence_pattern = r'(?<=[.!?;])\s+'
    sentences = re.split(sentence_pattern, text.strip())
    
    logger.debug(f"Split into {len(sentences)} initial sentences")
    
    # Process each sentence to ensure it's under the limit
    processed_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        if len(sentence) <= max_sentence_length:
            processed_sentences.append(sentence)
        else:
            # Break long sentences at commas or other natural break points
            sub_sentences = _break_long_sentence(sentence, max_sentence_length)
            processed_sentences.extend(sub_sentences)
    
    logger.debug(f"After processing: {len(processed_sentences)} sentences")
    
    # Group sentences into chunks under max_chunk_length
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in processed_sentences:
        sentence_len = len(sentence)
        # Only add space if this isn't the first sentence in the chunk
        if current_chunk:
            sentence_len += 1  # +1 for space between sentences
        
        if current_length + sentence_len <= max_chunk_length:
            current_chunk.append(sentence)
            current_length += sentence_len
        else:
            # Save current chunk and start new one
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = len(sentence)
    
    # Don't forget the last chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    logger.info(f"Created {len(chunks)} TTS chunks from {len(text)} chars of text")
    for i, chunk in enumerate(chunks):
        logger.debug(f"Chunk {i+1}: {len(chunk)} chars")
    
    return chunks


def _break_long_sentence(sentence, max_length):
    """
    Break a long sentence into smaller parts at natural break points.
    
    Tries to break at:
    1. Commas
    2. Conjunctions (and, or, but)
    3. Word boundaries (last resort)
    """
    if len(sentence) <= max_length:
        return [sentence]
    
    parts = []
    remaining = sentence
    
    while len(remaining) > max_length:
        # Find the best break point within max_length
        break_point = max_length
        
        # Try to break at comma
        comma_pos = remaining[:max_length].rfind(',')
        if comma_pos > max_length // 2:  # Only if comma is in latter half
            break_point = comma_pos + 1
        else:
            # Try to break at conjunction
            for conj in [' and ', ' or ', ' but ', ' which ', ' that ']:
                conj_pos = remaining[:max_length].rfind(conj)
                if conj_pos > max_length // 2:
                    break_point = conj_pos
                    break
            else:
                # Break at last space
                space_pos = remaining[:max_length].rfind(' ')
                if space_pos > 0:
                    break_point = space_pos
        
        parts.append(remaining[:break_point].strip())
        remaining = remaining[break_point:].strip()
    
    if remaining:
        parts.append(remaining)
    
    logger.debug(f"Broke long sentence ({len(sentence)} chars) into {len(parts)} parts")
    return parts


def text_to_speech_nospeak(text, output_path, language="en-US", model_name=None, speed=1.0):
    """
    Convert text to speech using NVIDIA Riva Magpie TTS model without playing audio.
    Voice configured via config.yml riva_tts_voice_name key.
    
    Handles long text by:
    1. Chunking text into segments respecting TTS limits (2000 chars total, 400 per sentence)
    2. Synthesizing each chunk separately
    3. Concatenating audio output
    """
    if not RIVA_AVAILABLE or tts_service is None:
        logger.error("NVIDIA Riva TTS service not available")
        print("ERROR: NVIDIA Riva TTS service not available")
        return False
    
    try:
        logger.info(f"🔊 Synthesizing speech for {len(text)} characters of text")
        print("🔊 Synthesizing speech with NVIDIA Magpie (no playback)...")
        
        # Get voice from config (None = use service default)
        voice_name = get_riva_voice_name()
        logger.debug(f"Using voice: {voice_name if voice_name else 'default'}")
        
        # Determine language code - NVIDIA Riva Magpie supports multilingual
        language_code = "en-US"
        if language == "te-IN":
            language_code = "en-US"  # Fallback to English for Telugu
        elif language == "hi-IN":
            language_code = "hi-IN"  # Hindi is supported
        elif language.startswith("en"):
            language_code = "en-US"
        
        # Chunk the text to respect TTS limits
        chunks = chunk_text_for_tts(text)
        
        if not chunks:
            logger.warning("No text chunks to synthesize")
            return False
        
        logger.info(f"Processing {len(chunks)} text chunks for TTS")
        
        # Synthesize each chunk and collect audio data
        all_audio_data = []
        
        for i, chunk in enumerate(chunks):
            logger.debug(f"Synthesizing chunk {i+1}/{len(chunks)} ({len(chunk)} chars)")
            
            # Apply SSML for speed control if needed
            final_text = chunk
            if speed != 1.0:
                rate_pct = int(speed * 100)
                final_text = f'<speak><prosody rate="{rate_pct}%">{chunk}</prosody></speak>'

            # Create TTS request for this chunk (only include voice_name if specified)
            req = {
                "text": final_text,
                "language_code": language_code,
                "encoding": riva.AudioEncoding.LINEAR_PCM,
                "sample_rate_hz": 16000,
            }
            if voice_name:
                req["voice_name"] = voice_name
            
            # Retry logic for TTS synthesis with timeout
            max_retries = 3
            retry_delay = 2
            
            for attempt in range(max_retries):
                try:
                    # Synthesize speech for this chunk with timeout (30 seconds)
                    with time_limit(30):
                        response = tts_service.synthesize(**req)
                    
                    # Convert raw PCM audio bytes to numpy array
                    chunk_audio = np.frombuffer(response.audio, dtype=np.int16)
                    all_audio_data.append(chunk_audio)
                    
                    logger.debug(f"Chunk {i+1} synthesized: {len(chunk_audio)} samples")
                    break  # Success, exit retry loop
                    
                except TimeoutException:
                    logger.warning(f"TTS timeout on chunk {i+1}, attempt {attempt+1}/{max_retries}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        logger.error(f"Chunk {i+1} timed out after {max_retries} attempts")
                        # Generate silent audio for failed chunk to maintain continuity
                        chunk_duration = len(chunk) * 0.08  # Rough estimate: 0.08s per char
                        silent_audio = np.zeros(int(16000 * chunk_duration), dtype=np.int16)
                        all_audio_data.append(silent_audio)
                        logger.warning(f"Inserted silence for failed chunk {i+1}")
                        break
                except grpc.RpcError as e:
                    logger.warning(f"gRPC error on chunk {i+1}, attempt {attempt+1}/{max_retries}: {e.code()} - {e.details()}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        # Final attempt failed, skip this chunk or fail
                        logger.error(f"Failed to synthesize chunk {i+1} after {max_retries} attempts")
                        # Generate silent audio for failed chunk to maintain continuity
                        chunk_duration = len(chunk) * 0.08  # Rough estimate: 0.08s per char
                        silent_audio = np.zeros(int(16000 * chunk_duration), dtype=np.int16)
                        all_audio_data.append(silent_audio)
                        logger.warning(f"Inserted silence for failed chunk {i+1}")
                        break
                except Exception as e:
                    logger.warning(f"Unexpected error on chunk {i+1}, attempt {attempt+1}/{max_retries}: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                    else:
                        logger.error(f"Failed to synthesize chunk {i+1} after {max_retries} attempts")
                        chunk_duration = len(chunk) * 0.08
                        silent_audio = np.zeros(int(16000 * chunk_duration), dtype=np.int16)
                        all_audio_data.append(silent_audio)
                        logger.warning(f"Inserted silence for failed chunk {i+1}")
                        break
        
        # Concatenate all audio chunks
        if len(all_audio_data) > 1:
            # Add small silence (0.3 seconds) between chunks for natural pauses
            silence = np.zeros(int(16000 * 0.3), dtype=np.int16)
            combined_audio = []
            for i, audio in enumerate(all_audio_data):
                combined_audio.append(audio)
                if i < len(all_audio_data) - 1:
                    combined_audio.append(silence)
            final_audio = np.concatenate(combined_audio)
        else:
            final_audio = all_audio_data[0]
        
        # Save the combined audio as WAV format
        # Note: Even if output_path ends in .mp3, we save as WAV (most players handle this)
        # For proper MP3 encoding, additional libraries like pydub would be needed
        actual_output = output_path.replace('.mp3', '.wav') if output_path.endswith('.mp3') else output_path
        sf.write(actual_output, final_audio, 16000, subtype='PCM_16')
        
        duration_seconds = len(final_audio) / 16000
        logger.info(f"✓ Speech synthesized: {duration_seconds:.1f}s audio saved to {actual_output}")
        print(f"✓ Speech synthesized and saved to {actual_output} (no playback)")
        return True
        
    except Exception as e:
        logger.error(f"ERROR in text_to_speech_nospeak: {e}", exc_info=True)
        print(f"ERROR in text_to_speech_nospeak: {e}")
        return False

def assemble_podcast_audio(
    turns_audio: list[np.ndarray], 
    sample_rate: int, 
    config: Any
) -> np.ndarray:
    """
    Assembles individual dialogue turns into a single podcast stream.
    Applies crossfading, normalization, and background music with ducking.
    """
    import pyloudnorm as pyln
    from scipy.io import wavfile

    if not turns_audio:
        return np.zeros(0, dtype=np.float32)

    overlap_ms = config.podcast_overlap_ms
    overlap_samples = int((overlap_ms / 1000.0) * sample_rate)
    
    # 1. Concatenation with Crossfading
    combined_audio = turns_audio[0]
    
    for i in range(1, len(turns_audio)):
        next_turn = turns_audio[i]
        
        if overlap_samples > 0 and len(combined_audio) > overlap_samples and len(next_turn) > overlap_samples:
            # Simple linear crossfade
            fade_out = np.linspace(1.0, 0.0, overlap_samples)
            fade_in = np.linspace(0.0, 1.0, overlap_samples)
            
            # Apply fade to the overlapping sections
            combined_audio[-overlap_samples:] *= fade_out
            next_turn_fade_in = next_turn[:overlap_samples] * fade_in
            
            # Mix the overlapping parts
            combined_audio[-overlap_samples:] += next_turn_fade_in
            
            # Append the rest of the next turn
            combined_audio = np.concatenate([combined_audio, next_turn[overlap_samples:]])
        else:
            combined_audio = np.concatenate([combined_audio, next_turn])

    # 2. Normalization (LUFS)
    # Convert to float64 for pyloudnorm if needed
    meter = pyln.Meter(sample_rate)
    loudness = meter.integrated_loudness(combined_audio)
    
    target_loudness = config.podcast_normalization_lufs
    normalized_audio = pyln.normalize.loudness(combined_audio, loudness, target_loudness)

    # 3. Background Music Integration
    bg_music_path = config.podcast_background_music_path
    if bg_music_path and os.path.exists(bg_music_path):
        try:
            # Load background music
            bg_sr, bg_data = wavfile.read(bg_music_path)
            
            # Ensure background music is same sample rate and mono
            if bg_sr != sample_rate:
                from scipy import signal
                num_samples = int(len(bg_data) * sample_rate / bg_sr)
                bg_data = signal.resample(bg_data, num_samples)
            
            if len(bg_data.shape) > 1:
                bg_data = bg_data.mean(axis=1) # Convert to mono
                
            # Normalize bg data to float32
            if bg_data.dtype != np.float32:
                bg_data = bg_data.astype(np.float32) / np.iinfo(bg_data.dtype).max

            # Loop bg music to match podcast length
            total_samples = len(normalized_audio)
            loops = (total_samples // len(bg_data)) + 1
            bg_looped = np.tile(bg_data, loops)[:total_samples]
            
            # Apply ducking (-30dB default)
            ducking_gain = 10**(config.podcast_ducking_db / 20.0)
            bg_looped *= ducking_gain
            
            # Mix
            final_podcast = normalized_audio + bg_looped
            
            # Re-normalize if clipping
            max_val = np.abs(final_podcast).max()
            if max_val > 1.0:
                final_podcast /= max_val
                
            return final_podcast
            
        except Exception as e:
            logger.error(f"Error mixing background music: {e}")
            return normalized_audio
            
    return normalized_audio
