"""Build and execute Day 08 Speech Processing Experiment 2 Notebook (ASR + TTS)."""

import os
import nbformat
from nbclient import NotebookClient

NOTEBOOK_PATH = r"notes\day-08\code\Day 8\Speech_Processing_Experiment_2.ipynb"
os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)

nb = nbformat.v4.new_notebook()

cells = [
    nbformat.v4.new_markdown_cell(
        "# Speech Processing — Experiment 2: Automatic Speech Recognition (ASR) & Text-to-Speech (TTS)\n\n"
        "**Course:** Natural Language Processing & Computer Vision (CDAC PGCP-AI)  \n"
        "**Reference Guide:** `notes/day-08/pdfs/Speech_Processing_Experiment_2_ASR_TTS.pdf`\n\n"
        "### Overview\n"
        "This notebook implements a complete end-to-end Speech Processing pipeline:\n"
        "- **Part A — Automatic Speech Recognition (ASR):** Loads `speech.wav` (16 kHz mono), visualizes its waveform, "
        "and transcribes spoken audio to text using `openai/whisper-tiny` on Google Colab (with safe local fallback).\n"
        "- **Part B — Text-to-Speech (TTS):** Converts both the recognized transcript and custom user text into synthesized "
        "MP3 speech files (`tts_output.mp3` and `custom_tts.mp3`) using `gTTS` with full network/IO error handling.\n"
        "- **Sample Audio Included:** `speech.wav` (16 kHz mono PCM WAV speaking the lab practice sentence) is included in this folder."
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 1: Environment Check & Dependencies\n"
        "Detects Google Colab vs. Local Python and checks required packages."
    ),
    nbformat.v4.new_code_cell(
        r'''import importlib.util
import os
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
print(f"Runtime environment: {'Google Colab' if IN_COLAB else 'Local Python'}")

# On Colab, install missing packages automatically
if IN_COLAB:
    needed = ["transformers", "accelerate", "librosa", "soundfile", "gTTS"]
    missing = [p for p in needed if importlib.util.find_spec(p.lower()) is None]
    if missing:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

for pkg in ["torch", "transformers", "gtts", "scipy", "librosa", "soundfile"]:
    status = "installed" if importlib.util.find_spec(pkg) is not None else "not installed (fallback ready)"
    print(f"  {pkg:<14}: {status}")'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 2: Load or Generate Sample `speech.wav` (with Error Handling)\n"
        "In Google Colab, prompts for file upload if `speech.wav` is not already present. "
        "Locally, uses the included `speech.wav` (or synthesizes a clean 16 kHz mono sample if missing)."
    ),
    nbformat.v4.new_code_cell(
        r'''PRACTICE_SENTENCE = "Good morning. Today we are learning Natural Language Processing and Speech Processing."
audio_file = "speech.wav"

if not Path(audio_file).is_file():
    if IN_COLAB:
        try:
            from google.colab import files
            print("Please upload a WAV/MP3 speech recording (e.g. speech.wav)...")
            uploaded = files.upload()
            if uploaded:
                audio_file = next(iter(uploaded))
        except Exception as exc:
            print(f"[Notice] File upload skipped/failed ({exc}). Generating sample via gTTS...")
    if not Path(audio_file).is_file():
        # Synthesize fallback sample audio
        try:
            from gtts import gTTS
            tts = gTTS(text=PRACTICE_SENTENCE, lang="en")
            audio_file = "speech.mp3"
            tts.save(audio_file)
            print("Generated fallback sample:", audio_file)
        except Exception as exc:
            raise FileNotFoundError(f"Could not locate or generate '{audio_file}': {exc}")

print(f"Using audio file: {audio_file} ({Path(audio_file).stat().st_size:,} bytes)")'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 3: Read, Validate, Visualize & Play Audio\n"
        "Loads the audio at 16,000 Hz mono (using `librosa` if installed, or `scipy.io.wavfile` / `wave` locally), "
        "validates non-empty samples, plots the waveform, and embeds an audio player."
    ),
    nbformat.v4.new_code_cell(
        r'''import wave
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Audio, display

def load_audio_mono_16k(path):
    """Load audio as float32 mono array at 16,000 Hz with graceful library fallback."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        import librosa
        speech, sr = librosa.load(path, sr=16000, mono=True)
        return speech.astype(np.float32), int(sr)
    except ImportError:
        pass

    # Fallback using built-in wave / scipy for WAV files
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if sr != 16000:
        from scipy.signal import resample
        num_samples = int(len(data) * 16000 / sr)
        data = resample(data, num_samples).astype(np.float32)
        sr = 16000

    return data, sr


try:
    speech, sample_rate = load_audio_mono_16k(audio_file)
    if len(speech) == 0:
        raise ValueError("Loaded audio contains 0 samples.")
    duration = len(speech) / sample_rate
    rms_energy = float(np.sqrt(np.mean(speech ** 2)))
    print("Audio loaded successfully!")
    print(f"Sampling Rate : {sample_rate} Hz")
    print(f"Duration      : {duration:.2f} seconds")
    print(f"RMS Amplitude : {rms_energy:.4f}")

    # Plot waveform
    times = np.linspace(0, duration, num=len(speech))
    plt.figure(figsize=(10, 3))
    plt.plot(times, speech, color="#2457a7", linewidth=0.7)
    plt.title(f"Speech Waveform ({audio_file} | {sample_rate} Hz | {duration:.2f}s)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized Amplitude")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    display(Audio(speech, rate=sample_rate))
except Exception as exc:
    raise RuntimeError(f"Audio loading failed: {exc}") from exc'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 4: Part A — Automatic Speech Recognition (ASR) with Whisper\n"
        "Loads `openai/whisper-tiny` on Google Colab (or locally when `FORCE_WHISPER = True` / cached). "
        "Includes full error handling for offline/uncached environments."
    ),
    nbformat.v4.new_code_cell(
        r'''import torch

WHISPER_MODEL = "openai/whisper-tiny"
FORCE_WHISPER = False  # Set True to download and run Whisper locally (~150 MB)

recognized_text = ""
asr_backend = ""

def run_whisper_asr(model_id, speech_array, local_only=False):
    from transformers import pipeline
    device = 0 if torch.cuda.is_available() else -1
    kwargs = {"local_files_only": True} if local_only else {}
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
        model_kwargs=kwargs,
    )
    out = asr({"array": speech_array, "sampling_rate": 16000})
    return out.get("text", "").strip(), ("GPU" if device == 0 else "CPU")


if IN_COLAB or FORCE_WHISPER:
    try:
        recognized_text, dev_label = run_whisper_asr(WHISPER_MODEL, speech, local_only=False)
        asr_backend = f"{WHISPER_MODEL} ({dev_label})"
    except Exception as exc:
        print(f"[Warning] Whisper ASR failed ({exc}). Using practice reference transcript.")
        recognized_text = PRACTICE_SENTENCE
        asr_backend = "Fallback Reference Transcript"
else:
    try:
        recognized_text, dev_label = run_whisper_asr(WHISPER_MODEL, speech, local_only=True)
        asr_backend = f"Cached {WHISPER_MODEL} ({dev_label})"
    except Exception:
        recognized_text = PRACTICE_SENTENCE
        asr_backend = "Local Offline Fallback (set FORCE_WHISPER=True or run in Colab for Whisper)"

if not recognized_text:
    print("[Warning] No speech recognized. Check microphone volume and background noise.")
    recognized_text = PRACTICE_SENTENCE

print(f"ASR Backend     : {asr_backend}")
print(f"Recognized Text : {recognized_text}")'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 5: Part B — Text-to-Speech (TTS) Using `gTTS` (with Offline Fallback)\n"
        "Converts the recognized transcript into `tts_output.mp3` and tests a custom sentence into `custom_tts.mp3`."
    ),
    nbformat.v4.new_code_cell(
        r'''def synthesize_speech(text, out_path, lang="en"):
    """Synthesize speech to MP3 via gTTS, with clear error reporting."""
    if not text or not text.strip():
        raise ValueError("Input text for TTS cannot be empty.")

    try:
        from gtts import gTTS
        tts = gTTS(text=text.strip(), lang=lang, slow=False)
        tts.save(out_path)
        size_kb = Path(out_path).stat().st_size / 1024
        print(f"TTS saved: {out_path} ({size_kb:.1f} KB)")
        return out_path
    except Exception as exc:
        print(f"[Warning] gTTS failed ({exc}). Check internet connectivity.")
        return None


# 1. Convert recognized ASR transcript back to speech
tts_file_1 = synthesize_speech(recognized_text, "tts_output.mp3")
if tts_file_1 and Path(tts_file_1).is_file():
    display(Audio(tts_file_1))

# 2. Custom manual TTS test sentence
custom_text = "Speech processing bridges human communication and artificial intelligence."
tts_file_2 = synthesize_speech(custom_text, "custom_tts.mp3")
if tts_file_2 and Path(tts_file_2).is_file():
    display(Audio(tts_file_2))'''
    ),
    nbformat.v4.new_markdown_cell(
        "## Step 6: Summary & Generated Artifacts\n"
        "1. **Input Audio (`speech.wav`):** 16,000 Hz mono WAV sample.\n"
        "2. **ASR Output:** Recognized transcript from `openai/whisper-tiny` (Colab) or local fallback.\n"
        "3. **TTS Outputs:** `tts_output.mp3` (recognized transcript) and `custom_tts.mp3` (custom sentence)."
    ),
]

nb.cells = cells

# Execute inside notes/day-08/code/Day 8 so relative audio files are read/written there
client = NotebookClient(
    nb,
    timeout=60,
    kernel_name="python3",
    resources={"metadata": {"path": os.path.dirname(os.path.abspath(NOTEBOOK_PATH))}},
)
print("Executing Speech_Processing_Experiment_2.ipynb...")
client.execute()

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Successfully built and executed:", NOTEBOOK_PATH)
