
from transformers import pipeline
import torch

device = 0 if torch.cuda.is_available() else -1

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
    device=device
)

def speech_to_text(audio_file):
    if audio_file is None:
        return ""

    result = asr(audio_file)

    return result["text"].strip()
