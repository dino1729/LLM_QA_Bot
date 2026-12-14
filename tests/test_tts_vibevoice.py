"""Offline tests for helper_functions/tts_vibevoice.py (no model, no GPU)."""
import importlib
import sys
from unittest.mock import MagicMock, patch

import numpy as np


def test_module_imports_without_pyaudio():
    """Regression: headless hosts without pyaudio must be able to use --local-tts."""
    saved = sys.modules.pop("helper_functions.tts_vibevoice", None)
    try:
        with patch.dict(sys.modules, {"pyaudio": None}):
            module = importlib.import_module("helper_functions.tts_vibevoice")
        assert hasattr(module, "VibeVoiceTTS")
    finally:
        sys.modules.pop("helper_functions.tts_vibevoice", None)
        if saved is not None:
            sys.modules["helper_functions.tts_vibevoice"] = saved


def test_list_speakers_scans_presets_without_loading_model(tmp_path):
    from helper_functions import tts_vibevoice

    voices = tmp_path / "demo" / "voices" / "streaming_model"
    (voices / "experimental").mkdir(parents=True)
    (voices / "en-Davis_man.pt").write_bytes(b"")
    (voices / "experimental" / "de-anna_woman.pt").write_bytes(b"")

    assert tts_vibevoice.list_speakers(str(tmp_path)) == ["de-anna_woman", "en-davis_man"]


def test_list_speakers_empty_when_not_installed(tmp_path):
    from helper_functions import tts_vibevoice

    assert tts_vibevoice.list_speakers(str(tmp_path / "missing")) == []


def test_synthesize_normalizes_curly_quotes():
    """Regression: typographic quotes must be converted to ASCII before tokenizing."""
    from helper_functions.tts_vibevoice import VibeVoiceTTS

    tts = VibeVoiceTTS.__new__(VibeVoiceTTS)
    tts._model = MagicMock()
    tts._processor = MagicMock()
    tts._processor.process_input_with_cached_prompt.side_effect = RuntimeError("stop here")
    tts._voice_prompt = None
    tts._torch = MagicMock()
    tts.device = "cpu"
    tts.cfg_scale = 1.5
    tts.sample_rate = 24000

    result = tts.synthesize("“It’s here,” she said. ‘Go.’")

    sent_text = tts._processor.process_input_with_cached_prompt.call_args.kwargs["text"]
    assert sent_text == "\"It's here,\" she said. 'Go.'"
    assert isinstance(result, np.ndarray) and len(result) == 0
