# modules/speech_engine.py
# Fixed:
#   - Auto-detects microphone (no more hardcoded DEVICE_INDEX=1)
#   - beam_size=5 for highest accuracy
#   - Better VAD parameters — doesn't cut off mid-sentence
#   - Tuned silence detection thresholds
#   - Continuous background recording

import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import threading
import os
from faster_whisper import WhisperModel

# ── CONFIG ────────────────────────────────────────────
SAMPLE_RATE       = 16000
MODEL_SIZE        = "base"
ANSWER_AUDIO_PATH = "D:/interview_system/temp_answer.wav"
FULL_AUDIO_PATH   = "D:/interview_system/full_interview.wav"

# Silence detection — tuned for interview speech
SILENCE_THRESHOLD = 0.008  # slightly lower = more sensitive to quiet voices
SILENCE_DURATION  = 3.0    # wait 3s of silence before stopping (don't cut off)
CHUNK_DURATION    = 0.1    # 100ms chunks


# ── AUTO-DETECT MICROPHONE ────────────────────────────
def _get_mic_device():
    """
    Auto-detect the best available microphone.
    Returns device index or None (uses system default).
    """
    try:
        devices = sd.query_devices()
        # Try to find a real microphone (not virtual/loopback)
        for i, d in enumerate(devices):
            if d['max_input_channels'] > 0:
                name = d['name'].lower()
                # Prefer real microphones
                if any(k in name for k in ['microphone', 'mic', 'input', 'realtek', 'headset', 'usb']):
                    print(f"🎤 Auto-selected microphone: [{i}] {d['name']}")
                    return i
        # If no preferred mic found, use default input
        default = sd.default.device[0]
        if default is not None and default >= 0:
            print(f"🎤 Using default mic: [{default}] {devices[default]['name']}")
            return default
    except Exception as e:
        print(f"⚠️ Mic detection error: {e}")
    print("🎤 Using system default microphone")
    return None  # None = sounddevice uses system default


DEVICE_INDEX = _get_mic_device()


# ── LOAD MODEL ONCE ───────────────────────────────────
print("🔄 Loading faster-whisper model... (one time only)")
whisper_model = WhisperModel(
    MODEL_SIZE,
    device="cpu",
    compute_type="int8",
    num_workers=2
)
print("✅ faster-whisper model loaded and ready!")


# ── CONTINUOUS RECORDING STATE ────────────────────────
_cont_chunks  = []
_cont_running = False
_cont_thread  = None
_cont_lock    = threading.Lock()


# ════════════════════════════════════════════
#  CONTINUOUS BACKGROUND RECORDING
# ════════════════════════════════════════════

def _cont_callback(indata, frames, time_info, status):
    if _cont_running:
        with _cont_lock:
            _cont_chunks.append(indata.copy())


def start_continuous_recording():
    global _cont_chunks, _cont_running, _cont_thread
    _cont_chunks  = []
    _cont_running = True

    def _run():
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                device=DEVICE_INDEX,
                callback=_cont_callback,
                blocksize=1024
            ):
                print("🔴 Continuous recording started")
                while _cont_running:
                    sd.sleep(100)
        except Exception as e:
            print(f"❌ Continuous recording error: {e}")

    _cont_thread = threading.Thread(target=_run, daemon=True)
    _cont_thread.start()


def stop_continuous_recording():
    global _cont_running
    _cont_running = False
    if _cont_thread and _cont_thread.is_alive():
        _cont_thread.join(timeout=3)

    with _cont_lock:
        if not _cont_chunks:
            return None, {}
        full_audio = np.concatenate(_cont_chunks, axis=0)

    try:
        wav.write(FULL_AUDIO_PATH, SAMPLE_RATE, full_audio)
        duration = len(full_audio) / SAMPLE_RATE
        print(f"✅ Full interview audio saved — {duration:.1f}s")
    except Exception as e:
        print(f"❌ Save error: {e}")
        return None, {}

    return FULL_AUDIO_PATH, _analyse_full_audio(full_audio, len(full_audio) / SAMPLE_RATE)


def _analyse_full_audio(audio_data, duration_seconds):
    try:
        audio_float    = audio_data.astype(np.float32) / 32768.0
        amplitude      = np.abs(audio_float).flatten()
        silence_ratio  = np.sum(amplitude < SILENCE_THRESHOLD) / max(1, len(amplitude))
        speaking_ratio = 1.0 - silence_ratio
        rms_energy     = float(np.sqrt(np.mean(audio_float ** 2)))
        audio_score    = min(10, round((min(10, rms_energy * 500) * 0.4) + (speaking_ratio * 10 * 0.6), 1))
        return {
            "total_duration_seconds"  : round(duration_seconds, 1),
            "speaking_time_seconds"   : round(duration_seconds * speaking_ratio, 1),
            "silence_time_seconds"    : round(duration_seconds * silence_ratio, 1),
            "speaking_ratio_percent"  : round(speaking_ratio * 100, 1),
            "silence_ratio_percent"   : round(silence_ratio  * 100, 1),
            "avg_volume_level"        : round(rms_energy * 100, 2),
            "audio_confidence_score"  : audio_score,
            "audio_file"              : FULL_AUDIO_PATH
        }
    except Exception as e:
        print(f"❌ Audio analysis error: {e}")
        return {}


# ════════════════════════════════════════════
#  SMART LISTENING — accurate silence detection
# ════════════════════════════════════════════

def smart_listen(max_duration=15):
    """
    Listen for up to max_duration seconds.
    Stops early only after SILENCE_DURATION seconds of continuous silence
    AFTER the user has spoken (so we don't cut off mid-sentence).
    Returns: (audio_data, did_user_speak)
    """
    print(f"👂 Smart listening for up to {max_duration}s...")
    chunks             = []
    chunk_frames       = int(SAMPLE_RATE * CHUNK_DURATION)
    max_chunks         = int(max_duration / CHUNK_DURATION)
    silence_chunks_req = int(SILENCE_DURATION / CHUNK_DURATION)
    consecutive_silent = 0
    user_spoke         = False
    spoke_chunks       = 0  # how many chunks had speech

    try:
        stream_kwargs = dict(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=chunk_frames
        )
        if DEVICE_INDEX is not None:
            stream_kwargs["device"] = DEVICE_INDEX

        with sd.InputStream(**stream_kwargs) as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_frames)
                chunks.append(chunk.copy())

                amplitude = np.abs(chunk.astype(np.float32) / 32768.0).mean()

                if amplitude > SILENCE_THRESHOLD:
                    user_spoke         = True
                    spoke_chunks      += 1
                    consecutive_silent = 0
                else:
                    consecutive_silent += 1

                # Only stop early if:
                # 1. User has spoken for at least 1 second (10 chunks)
                # 2. Then been silent for SILENCE_DURATION seconds
                if user_spoke and spoke_chunks >= 10 and consecutive_silent >= silence_chunks_req:
                    print(f"✅ User finished speaking — stopping early")
                    break

    except Exception as e:
        print(f"❌ Smart listen error: {e}")
        return None, False

    if not chunks:
        return None, False

    audio_data = np.concatenate(chunks, axis=0)
    duration   = len(audio_data) / SAMPLE_RATE
    print(f"👂 Captured {duration:.1f}s | Spoke: {user_spoke} | Spoke chunks: {spoke_chunks}")
    return audio_data, user_spoke


def listen_for_yes_no(duration=6):
    """Listen for yes/no response. Returns 'yes', 'no', or 'unclear'."""
    print("👂 Listening for yes/no...")
    audio_data, spoke = smart_listen(max_duration=duration)

    if not spoke or audio_data is None:
        return "unclear"

    try:
        wav.write(ANSWER_AUDIO_PATH, SAMPLE_RATE, audio_data)
        segments, _ = whisper_model.transcribe(
            ANSWER_AUDIO_PATH,
            language="en",
            beam_size=3,
            vad_filter=True
        )
        text = " ".join([s.text.strip() for s in segments]).strip().lower()
        print(f"👂 Heard: '{text}'")

        yes_words = ["yes", "yeah", "yep", "sure", "i know", "i do", "okay",
                     "ok", "go on", "continue", "go ahead", "i will", "i can"]
        no_words  = ["no", "nope", "don't know", "dont know", "skip", "next",
                     "pass", "no idea", "i don't", "can't", "cannot", "nothing"]

        if any(w in text for w in yes_words):
            return "yes"
        if any(w in text for w in no_words):
            return "no"
        return "unclear"

    except Exception as e:
        print(f"❌ Yes/no detection error: {e}")
        return "unclear"
    finally:
        try:
            if os.path.exists(ANSWER_AUDIO_PATH):
                os.remove(ANSWER_AUDIO_PATH)
        except Exception:
            pass


def transcribe_audio(audio_file_path):
    """
    Transcribe audio file using faster-whisper.
    Uses beam_size=5 for highest accuracy.
    """
    try:
        print("🧠 Transcribing...")
        segments, info = whisper_model.transcribe(
            audio_file_path,
            language="en",
            beam_size=5,          # 5 = highest accuracy (was 3 before)
            best_of=5,            # consider 5 candidates
            vad_filter=True,      # skip silence
            vad_parameters=dict(
                min_silence_duration_ms=600,   # wait 600ms before cutting
                speech_pad_ms=200              # pad 200ms around speech
            ),
            condition_on_previous_text=True,   # improves continuity
            word_timestamps=False
        )
        transcript = " ".join([s.text.strip() for s in segments]).strip()

        # Clean up common transcription artifacts
        transcript = re.sub(r'\s+', ' ', transcript)  # normalize spaces
        transcript = transcript.strip()

        print(f"✅ Transcript: {transcript}")
        return transcript if transcript else None

    except Exception as e:
        print(f"❌ Transcription error: {e}")
        return None


def record_and_transcribe(duration=15):
    """
    Smart record + transcribe for one answer.
    Stops early when user finishes speaking.
    """
    audio_data, spoke = smart_listen(max_duration=duration)

    if not spoke or audio_data is None:
        print("⚠️ No speech detected")
        return None

    try:
        wav.write(ANSWER_AUDIO_PATH, SAMPLE_RATE, audio_data)
    except Exception as e:
        print(f"❌ Save error: {e}")
        return None

    transcript = transcribe_audio(ANSWER_AUDIO_PATH)

    try:
        if os.path.exists(ANSWER_AUDIO_PATH):
            os.remove(ANSWER_AUDIO_PATH)
    except Exception:
        pass

    return transcript


# Add missing import for re
import re


# ── TEST ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🧪 Testing speech engine...")
    print(f"📌 Using mic device: {DEVICE_INDEX}")
    print("Speak for 5 seconds after this message!\n")
    result = record_and_transcribe(duration=5)
    if result:
        print(f"\n✅ You said: '{result}'")
    else:
        print("\n❌ Could not transcribe. Check microphone.")