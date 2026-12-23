import io
import re
import wave
import numpy as np
import eng_to_ipa as ipa
from scipy.signal import butter, lfilter
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from huggingface_hub import HfApi, hf_hub_download
from piper.voice import PiperVoice, SynthesisConfig

app = FastAPI()
MY_API_KEY = "kurdish-tts-secret-2026"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

REPO_ID = "RevgeAI/vekol-tts-ckb-edge"
api = HfApi()
repo_files = api.list_repo_files(repo_id=REPO_ID)
onnx_file = next(f for f in repo_files if f.endswith(".onnx"))
json_file = next(f for f in repo_files if f.endswith(".onnx.json"))

model_path = hf_hub_download(repo_id=REPO_ID, filename=onnx_file)
config_path = hf_hub_download(repo_id=REPO_ID, filename=json_file)
voice = PiperVoice.load(model_path, config_path=config_path)

ONES = ["", "یەک", "دوو", "سێ", "چوار", "پێنج", "شەش", "حەوت", "هەشت", "نۆ"]
TEENS = ["دە", "یازدە", "دوازدە", "سێزدە", "چواردە", "پازدە", "شازدە", "حەڤدە", "هەژدە", "نۆزدە"]
TENS = ["", "", "بیست", "سی", "چل", "پەنجا", "شەست", "حەفتا", "هەشتا", "نەوەد"]
HUNDREDS = ["", "سەد", "دوو سەد", "سێ سەد", "چوار سەد", "پێنج سەد", "شەش سەد", "حەوت سەد", "هەشت سەد", "نۆ سەد"]

def num_to_kurdish(n: int) -> str:
    if n == 0: return "سفر"
    if n < 0: return "سالب " + num_to_kurdish(-n)
    parts = []
    if n >= 1000000:
        parts.append(num_to_kurdish(n // 1000000) + " ملیۆن")
        n %= 1000000
    if n >= 1000:
        thousands = n // 1000
        parts.append("هەزار" if thousands == 1 else num_to_kurdish(thousands) + " هەزار")
        n %= 1000
    if n >= 100:
        parts.append(HUNDREDS[n // 100])
        n %= 100
    if n >= 20:
        parts.append(TENS[n // 10])
        if n % 10 > 0: parts.append(ONES[n % 10])
    elif n >= 10:
        parts.append(TEENS[n - 10])
    elif n > 0:
        parts.append(ONES[n])
    return " و ".join(parts)

IPA_TO_CKB = {
    "ʃ": "ش", "tʃ": "چ", "dʒ": "ج", "θ": "س", "ð": "ز", "ŋ": "نگ",
    "aɪ": "ای", "eɪ": "ەی", "oʊ": "ۆ", "aʊ": "او", "ɔɪ": "ۆی",
    "iː": "یی", "uː": "وو", "ɑː": "ا", "ɔː": "ۆ", "ɜː": "ێ",
    "ɪ": "ی", "ʊ": "و", "ɛ": "ێ", "æ": "ا", "ʌ": "ە", "ə": "ە",
    "p": "پ", "b": "ب", "t": "ت", "d": "د", "k": "ک", "g": "گ",
    "f": "ف", "v": "ڤ", "s": "س", "z": "ز", "h": "هـ", "m": "م",
    "n": "ن", "l": "ل", "r": "ڕ", "j": "ی", "w": "و"
}

def english_to_kurdish_phonetics(match):
    word = match.group(0)
    if word.isupper() and len(word) <= 4:
        letters = {"A":"ئەی","B":"بی","C":"سی","D":"دی","E":"ئی","F":"ئێف","G":"جی","H":"ئێچ","I":"ئای","J":"جەی","K":"کەی","L":"ئێڵ","M":"ئێم","N":"ئێن","O":"ئۆ","P":"پی","Q":"کیو","R":"ئار","S":"ئێس","T":"تی","U":"یو","V":"ڤی","W":"دەبڵیو","X":"ئێکس","Y":"وای","Z":"زێد"}
        return " ".join([letters.get(c, c) for c in word])
    phonetic = ipa.convert(word.lower()).replace("ˈ", "").replace("ˌ", "").replace("*", "")
    for k, v in sorted(IPA_TO_CKB.items(), key=lambda x: -len(x[0])):
        phonetic = phonetic.replace(k, v)
    return phonetic

def deep_normalize_ckb(text: str) -> str:
    trans_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    text = text.translate(trans_digits)
    text = text.replace("%", " لە سەد ")
    text = re.sub(r'\d+', lambda m: " " + num_to_kurdish(int(m.group(0))) + " ", text)
    text = re.sub(r'[A-Za-z]+', english_to_kurdish_phonetics, text)
    text = text.replace("ك", "ک").replace("ي", "ی").replace("ى", "ی").replace("ة", "ە")
    text = re.sub(r'ه(?=\s|[،\.؟!؛]|$)', 'ە', text)
    text = re.sub(r'[*#_`~«»"()]', ' ', text)
    text = text.replace("،", " ، ").replace(".", " . ").replace("؟", " ؟ ").replace("!", " ! ")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def studio_mastering(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    audio_float = samples.astype(np.float32) / 32768.0
    nyq = 0.5 * sample_rate
    b, a = butter(4, 7500.0 / nyq, btype='low')
    warm_audio = lfilter(b, a, audio_float)
    max_val = np.max(np.abs(warm_audio))
    if max_val > 0:
        warm_audio = (warm_audio / max_val) * 0.92
    return (warm_audio * 32767.0).astype(np.int16)

class TTSRequest(BaseModel):
    text: str

@app.get("/")
def health_check():
    return {"status": "Unlimited Sorani TTS Server is Running"}

@app.post("/tts")
def generate_tts(req: TTSRequest, x_api_key: str = Header(None)):
    if x_api_key != MY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    clean_text = deep_normalize_ckb(req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Empty text")

    # دابەشکردنی دەقەکە لەسەر خاڵ، فاریزە، پرسیار و سەرسوڕمان
    segments = re.split(r'([،\.؟!؛])', clean_text)
    syn_config = SynthesisConfig(length_scale=1.0, noise_scale=0.667, noise_w_scale=0.8)
    
    all_frames = []
    wav_params = None

    for i in range(0, len(segments), 2):
        chunk = segments[i].strip()
        punct = segments[i + 1] if i + 1 < len(segments) else ""
        
        if not chunk:
            continue

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(chunk, wav_file, syn_config=syn_config)
            else:
                voice.synthesize(chunk, wav_file, length_scale=1.0)
        
        buf.seek(0)
        with wave.open(buf, "rb") as w_in:
            if wav_params is None:
                wav_params = w_in.getparams()
            frames = np.frombuffer(w_in.readframes(w_in.getnframes()), dtype=np.int16)
            all_frames.append(frames)

        # دانانی بێدەنگی سروشتی بەپێی نیشانەی خاڵبەندییەکە
        if punct == "،":
            pause_sec = 0.28
        elif punct in [".", "؟", "!", "؛"]:
            pause_sec = 0.52
        else:
            pause_sec = 0.35
            
        silence = np.zeros(int(wav_params.framerate * pause_sec), dtype=np.int16)
        all_frames.append(silence)

    if not all_frames or wav_params is None:
        raise HTTPException(status_code=400, detail="No valid text to synthesize")

    combined_frames = np.concatenate(all_frames)
    mastered_frames = studio_mastering(combined_frames, wav_params.framerate)
    
    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as w_out:
        w_out.setnchannels(wav_params.nchannels)
        w_out.setsampwidth(wav_params.sampwidth)
        w_out.setframerate(wav_params.framerate)
        w_out.writeframes(mastered_frames.tobytes())
        
    return Response(content=out_buf.getvalue(), media_type="audio/wav")
