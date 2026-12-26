"""Minimal ASR diagnostic — no Qt, no hotkeys, no Ollama."""
import time
import numpy as np
from faster_whisper import WhisperModel
import ctranslate2

print(f"ctranslate2 {ctranslate2.__version__}")
print(f"CUDA devices: {ctranslate2.get_cuda_device_count()}")
print(f"supported compute types: {ctranslate2.get_supported_compute_types('cuda')}")

for ct in ["float16", "int8_float16", "float32"]:
    print(f"\n=== {ct} ===")
    t0 = time.time()
    m = WhisperModel("medium", device="cuda", compute_type=ct)
    print(f"  load: {time.time() - t0:.2f}s")

    audio = np.zeros(16000, dtype=np.float32)
    for i in range(3):
        t = time.time()
        segs, _ = m.transcribe(audio, language="en", vad_filter=False, beam_size=1)
        for _ in segs:
            pass
        print(f"  transcribe #{i+1}: {time.time() - t:.2f}s")