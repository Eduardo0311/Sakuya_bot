# Sakuya — Local Voice Assistant

A fully local voice assistant with a Live2D avatar. Speech-to-text with
faster-whisper, LLM responses via Ollama, text-to-speech with Kokoro,
tool calling lip-sync driven by a transparent always-on-top Live2D viewer.

Everything runs on your machine. No API keys, no cloud, no telemetry.

Why Sakuya? I like her :)

## Features

- **Push-to-talk** via global hotkey (works even when the viewer has focus)
- **Local ASR** with faster-whisper (CUDA-accelerated, CPU fallback)
- **Local LLM** through Ollama (any Ollama model)
- **Local TTS** with Kokoro-82M (24 kHz, GPU-accelerated)
- **Live2D avatar** with real-time lip-sync driven by WAV RMS
- **Persistent history** per day (JSON), with automatic context loading
- **Tool calling** With basic tools like open_url, web_search, get_datetime
- **Configurable settings dialog** (F9), no JSON editing required
- **Graceful fallbacks**: CUDA → CPU for both ASR and TTS
- **Configuration file** for configuration: `settings.json`

```bash
┌─────────────┐     ┌───────────┐    ┌────────────┐    ┌───────────┐
│ Microphone  │───> │ Whisper   │───>│ Ollama     │───>│ Kokoro    │
│ (F2 hold)   │     │ (faster-  │    │ (Qwen 3.5) │    │ TTS       │
└─────────────┘     │ whisper)  │    └────────────┘    └─────┬─────┘
                    └───────────┘                            │
                                                             ▼
                                        ┌────────────────────────────────────────────┐
                                        │ Live2D viewer (PySide6 + live2d-py)        │
                                        │ always-on-top, transparent, lip-sync       │
                                        └────────────────────────────────────────────┘
```

## Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| CPU | Any modern x86_64 | — |
| RAM | 8 GB | 16 GB |
| GPU | NVIDIA, CUDA-capable | RTX 30xx / 40xx / 50xx |
| VRAM | 8 GB | 8 GB+ |

**On Blackwell (RTX 50xx):** see the [Blackwell note](#blackwell-rtx-50xx-note) in Troubleshooting. tl;dr: use `compute_type="int8_float16"` for ASR, not `float16`.

### Software

- **Python 3.11+**
- **NVIDIA driver** with CUDA support (for GPU acceleration)
- **CUDA 12.8 runtime + cuDNN 9** (for RTX 50xx; CUDA 12.4+ for older GPUs)
- **Ollama** installed and running (`ollama serve`)

## Installation

### 1. Install Ollama and pull a model

```bash
# Download Ollama: https://ollama.com/download
ollama serve          # runs on http://127.0.0.1:11434
ollama pull qwen3.5:4b (or any model you have)
```

### 2. Clone and create a virtual environment
```bash
git clone <this-repo>
cd Sakuya_bot
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux / macOS
```

### 3. Install PyTorch with CUDA first
### PyTorch wheels are CUDA-version-specific. Install the right one before requirements.txt:

```bash
# RTX 50xx (Blackwell, CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# RTX 30xx / 40xx (CUDA 12.4)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

python main.py
```

On the first run, settings.json is created automatically with defaults.
The Live2D model is downloaded if not present; Whisper and Kokoro download
on first load. Subsequent launches are much faster (see Warm-up times).

### Quick Start

```bash
python main.py                # start the assistant
python main.py --settings     # open the settings dialog only (no bot)
python main.py --init-config  # reset settings.json to defaults
```

## Project Structure
```bash
audio_cache/         Generated WAVs (per turn, unique names)
Your_liv2d_model/
    └──Sakuya_bot/
        ├── tests/               Unit tests
        │   └── test_bot.py
        ├── main.py              Entrypoint: args, config, logging, handoff
        ├── app.py               Qt shell: AppState, factories, run_app
        ├── bot.py               SakuyaBot loop + Protocols (testable)
        ├── config.py            Typed config, JSON persistence, validation
        ├── keymap.py            str ↔ pynput key translation
        ├── logging_config.py    Central logging setup (with force reconfig)
        ├── settings_dialog.py   Qt dialog with one tab per config section
        ├── ai_connection.py     AIConnection, Ollama client, retry/timeout
        ├── tools.py             Tool calling with open_url, web_search, get_datetime
        ├── historial.py         ChatHistory, JSON per day, atomic writes
        ├── listener.py          Microphone + faster-whisper ASR
        ├── tts.py               Kokoro TTS wrapper
        ├── viewer.py            Live2D viewer (QOpenGLWidget)
        └── hotkeys.py           Global hotkey listener (pynput)
chat_history.json    Generated on first turn
personality.md       Optional: overrides system_prompt
README.md
requirements.txt
settings.json        Generated on first run
```


## Key fields

- **ai.temperature (0.0–2.0):** 1.5 is creative and chatty. 0.8 is
more focused and shorter — recommended for snappier responses.

- **ai.num_ctx:** context window in tokens. 4096 is enough for
max_context_pairs: 20 with short replies; larger values eat VRAM.

- **ai.num_gpu:** 99 means "all layers on GPU". Any other number
forces that many layers, useful when VRAM is tight.

- **ai.num_predict:** max tokens generated per reply. 200 caps
runaway responses; -1 means unlimited.

- **ai.keep_alive:** how long Ollama keeps the model loaded after
the last request. "5m" unloads after 5 minutes of idle.

- **asr.compute_type:** int8_float16 on Blackwell, float16 on
Ampere/Hopper. See Troubleshooting.

- **tts.voice:** any Kokoro voice. af_heart, am_adam, bf_emma,
etc. See the Kokoro voice list
for the full catalogue.

- **hotkeys.*:** single characters ("r") or named keys
("f1".."f12", "space", "tab", "esc", …).

## personality.md
If present, its full contents replace ai.system_prompt. Use it for
long-form character descriptions. Missing file → falls back to
system_prompt with an INFO log. The project already comes with 
a personality.md file for demo purposes, but you can change it 
however you want.

## Tool calling
The bot allows you to execute commands using your voice, such as "Open YouTube," 
"Search for a recipe," and "Tell me the current time."

## Troubleshooting
This is the first version, so a lot of things were tested only on a RTX 5060.


### Warm-up times
Scenario | Expected
|---|---|
First python main.py on a fresh CUDA driver install | 10–20 s (JIT for your GPU arch) 
Second python main.py | 2–4 s (kernel cache hit)
ASR warm-up after int8_float16 fix | < 1 s
Subsequent turns (same process) | 0.1–0.5 s

### CUDA init fails (ASR or TTS)
Look for:

```bash
WARNING listener | CUDA ASR init failed (...); falling back to CPU (int8)
WARNING tts      | CUDA TTS init failed (...); falling back to CPU.
```

Both fallbacks work but are slow. Investigate:
- nvidia-smi — driver loaded? GPU visible?
- python -c "import torch; print(torch.cuda.is_available())"
- cuDNN 9 installed? (cuDNN directory in your NVIDIA install)
- PATH includes the NVIDIA wheel bin/ dirs (handled by
listener.prepare_cuda_env())

### Live2D viewer doesn't appear

- Check if your live2d model has moc3 file 
(It's recommended that you use models Cubism 3+)
- Check viewer.model_path exists — the app fails fast with a clear
error before opening a window.
- personality.md missing? Not fatal, falls back to system_prompt.
- If the viewer flashes and closes: initializeGL threw. Check the
log for Could not load Live2D model with a traceback.

## License
MIT

## Credits
- faster-whisper — CTranslate2-based ASR
- Kokoro — TTS
- Ollama — local LLM runtime
- live2d-py — Live2D Python bindings
- PySide6 — Qt bindings
- sounddevice — audio I/O
- pynput — global hotkeys