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

try:
    import lameenc
    HAS_LAMEENC = True
except ImportError:
    HAS_LAMEENC = False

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

# فەرهەنگی وشە تەکنەلۆژی و باوەکان بۆ گۆکردنی ڕەوان
CUSTOM_TECH_DICT = {
    "gemini": "جێمینای",
    "qwen": "کوین",
    "chatgpt": "چات جی پی تی",
    "whatsapp": "واتسئەپ",
    "tiktok": "تیکتۆک",
    "facebook": "فەیسبووک",
    "messenger": "ماسێنجەر",
    "instagram": "ئینستاگرام",
    "youtube": "یوتیوب",
    "google": "گووگڵ",
    "chrome": "کڕۆم",
    "android": "ئەندرۆید",
    "iphone": "ئایفۆن",
    "github": "گیتهەب",
    "python": "پایتۆن",
    "docker": "دۆکەر",
    "arena": "ئەرینا",
    "claude": "کلۆد",
    "openai": "ئۆپن ئەی ئای",
    "telegram": "تێلێگرام",
    "snapchat": "سناپچات",
    "wifi": "وای فای",
    "internet": "ئینتەرنێت",
}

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

def decimal_to_kurdish(match) -> str:
    whole = num_to_kurdish(int(match.group(1)))
    frac_str = match.group(2)
    if frac_str.startswith("0") and len(frac_str) > 1:
        frac = " ".join(num_to_kurdish(int(d)) for d in frac_str)
    else:
        frac = num_to_kurdish(int(frac_str))
    return f" {whole} پۆینت {frac} "

IPA_TO_CKB = {
    "ʃ": "ش", "tʃ": "چ", "dʒ": "ج", "θ": "س", "ð": "ز", "ŋ": "نگ",
    "aɪ": "ای", "eɪ": "ەی", "oʊ": "ۆ", "aʊ": "او", "ɔɪ": "ۆی",
    "iː": "یی", "uː": "وو", "ɑː": "ا", "ɔː": "ۆ", "ɜː": "ێ",
    "ɪ": "ی", "ʊ": "و", "ɛ": "ێ", "æ": "ا", "ʌ": "ە", "ə": "ە",
    "p": "پ", "b": "ب", "t": "ت", "d": "د", "k": "ک", "g": "گ",
    "f": "ف", "v": "ڤ", "s": "س", "z": "ز", "h": "هـ", "m": "م",
    "n": "ن", "l": "ل", "r": "ڕ", "j": "ی", "w": "و"
}

def english_to_kurdish_phonetics(match) -> str:
    word = match.group(0)
    lower_word = word.lower()
    if lower_word in CUSTOM_TECH_DICT:
        return CUSTOM_TECH_DICT[lower_word]
    if word.isupper() and len(word) <= 4:
        letters = {"A":"ئەی","B":"بی","C":"سی","D":"دی","E":"ئی","F":"ئێف","G":"جی","H":"ئێچ","I":"ئای","J":"جەی","K":"کەی","L":"ئێڵ","M":"ئێم","N":"ئێن","O":"ئۆ","P":"پی","Q":"کیو","R":"ئار","S":"ئێس","T":"تی","U":"یو","V":"ڤی","W":"دەبڵیو","X":"ئێکس","Y":"وای","Z":"زێد"}
        return " ".join([letters.get(c, c) for c in word])
    phonetic = ipa.convert(lower_word).replace("ˈ", "").replace("ˌ", "").replace("*", "")
    for k, v in sorted(IPA_TO_CKB.items(), key=lambda x: -len(x[0])):
        phonetic = phonetic.replace(k, v)
    return phonetic

def deep_normalize_ckb(text: str) -> str:
    # لابردنی لینکەکان
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    # گۆڕینی دێڕی نوێ بۆ وەستان (بۆ لیست و وەڵامەکانی AI)
    text = re.sub(r'\n+', ' . ', text)
    # گۆڕینی ژمارەی عەرەبی و فارسی بۆ ئینگلیزی
    trans_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    text = text.translate(trans_digits)
    # گۆڕینی ژمارە دەییەکان (وەک 3.5) پێش ژمارە تەواوەکان
    text = re.sub(r'(\d+)\.(\d+)', decimal_to_kurdish, text)
    text = text.replace("%", " لە سەد ")
    text = re.sub(r'\d+', lambda m: " " + num_to_kurdish(int(m.group(0))) + " ", text)
    # گۆڕینی وشە ئینگلیزییەکان
    text = re.sub(r'[A-Za-z]+', english_to_kurdish_phonetics, text)
    # ڕێکخستنی پیتە کوردییەکان
    text = text.replace("ك", "ک").replace("ي", "ی").replace("ى", "ی").replace("ة", "ە")
    text = re.sub(r'ه(?=\s|[،\.؟!؛]|$)', 'ە', text)
    # لابردنی ئیمۆجی و هێما زیادەکانی Markdown
    text = re.sub(r'[^\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\s،\.؟!؛]', ' ', text)
    # ڕێکخستنی خاڵبەندی
    text = text.replace("،", " ، ").replace(".", " . ").replace("؟", " ؟ ").replace("!", " ! ").replace("؛", " ؛ ")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def trim_silence(frames: np.ndarray, threshold: int = 250, pad: int = 400) -> np.ndarray:
    non_silent = np.where(np.abs(frames) > threshold)[0]
    if len(non_silent) == 0:
        return frames
    start = max(0, non_silent[0] - pad)
    end = min(len(frames), non_silent[-1] + pad)
    return frames[start:end]

def apply_fade(frames: np.ndarray, sample_rate: int, fade_ms: int = 10) -> np.ndarray:
    fade_len = int(sample_rate * (fade_ms / 1000.0))
    if len(frames) < fade_len * 2 or fade_len == 0:
        return frames
    out = frames.astype(np.float32)
    out[:fade_len] *= np.linspace(0.0, 1.0, fade_len)
    out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)
    return out.astype(np.int16)

def studio_mastering(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    audio_float = samples.astype(np.float32) / 32768.0
    nyq = 0.5 * sample_rate
    # فلتەری High-Pass (٨٠ هێرتز) بۆ ڕوونی دەنگ لەسەر مۆبایل
    b_hp, a_hp = butter(2, 80.0 / nyq, btype='high')
    audio_float = lfilter(b_hp, a_hp, audio_float)
    # فلتەری Low-Pass (٧٥٠٠ هێرتز) بۆ لابردنی زیکەزیک
    b_lp, a_lp = butter(4, 7500.0 / nyq, btype='low')
    warm_audio = lfilter(b_lp, a_lp, audio_float)
    max_val = np.max(np.abs(warm_audio))
    if max_val > 0:
        warm_audio = (warm_audio / max_val) * 0.92
    return (warm_audio * 32767.0).astype(np.int16)

class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0  # ستاندارد هەر 1.0ـە، بەڵام دەتوانیت لە نێوان 0.5 تا 2.0 بیگۆڕیت

@app.get("/")
def health_check():
    return {
        "status": "Unlimited Sorani TTS Server is Running",
        "format": "mp3" if HAS_LAMEENC else "wav"
    }

@app.post("/tts")
def generate_tts(req: TTSRequest, x_api_key: str = Header(None)):
    if x_api_key != MY_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    
    clean_text = deep_normalize_ckb(req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Empty text")

    safe_speed = max(0.5, min(2.0, req.speed))
    length_scale = 1.0 / safe_speed
    syn_config = SynthesisConfig(length_scale=length_scale, noise_scale=0.667, noise_w_scale=0.8)

    segments = re.split(r'([،\.؟!؛])', clean_text)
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
                voice.synthesize(chunk, wav_file, length_scale=length_scale)
        
        buf.seek(0)
        with wave.open(buf, "rb") as w_in:
            if wav_params is None:
                wav_params = w_in.getparams()
            frames = np.frombuffer(w_in.readframes(w_in.getnframes()), dtype=np.int16)
            frames = trim_silence(frames)
            frames = apply_fade(frames, wav_params.framerate)
            all_frames.append(frames)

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
    
    # گۆڕین بۆ MP3 بە کوالێتی بەرز و قەبارەی زۆر بچووک
    if HAS_LAMEENC:
        encoder = lameenc.Encoder()
        encoder.set_bit_rate(128)
        encoder.set_in_sample_rate(wav_params.framerate)
        encoder.set_channels(wav_params.nchannels)
        encoder.set_quality(2)
        mp3_data = encoder.encode(mastered_frames.tobytes())
        mp3_data += encoder.flush()
        return Response(content=bytes(mp3_data), media_type="audio/mpeg")
    
    # یەدەگ بۆ WAV ئەگەر lameenc دانەمەزرابێت
    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as w_out:
        w_out.setnchannels(wav_params.nchannels)
        w_out.setsampwidth(wav_params.sampwidth)
