import os
from dotenv import load_dotenv
load_dotenv("app/.env")

hf_token = os.environ.get("HUGGINGFACE_TOKEN")
print("Token:", hf_token)

try:
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    print("Pyannote loaded successfully:", pipeline)
except Exception as e:
    print("Pyannote error:", type(e).__name__, e)
