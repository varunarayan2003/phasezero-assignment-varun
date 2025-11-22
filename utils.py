# utils.py
import os
import tempfile
import subprocess
import re
from typing import Dict

try:
    from pytube import YouTube
except Exception:
    YouTube = None

def download_audio_from_youtube(url: str, out_path: str) -> str:
    import yt_dlp
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': out_path,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'quiet': True,
        'no_warnings': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    base = out_path.rsplit('.', 1)[0]
    wav_path = base + '.wav'
    if not os.path.exists(wav_path):
        for f in os.listdir(os.path.dirname(out_path)):
            if f.endswith('.wav'):
                return os.path.join(os.path.dirname(out_path), f)
    return wav_path

def extract_audio_from_mp4_url(url: str) -> str:
    tmpdir = tempfile.mkdtemp()
    out_wav = os.path.join(tmpdir, 'audio.wav')
    cmd = ['ffmpeg', '-y', '-i', url, '-vn', '-ac', '1', '-ar', '16000', '-f', 'wav', out_wav]
    subprocess.run(cmd, check=True)
    return out_wav

def transcribe_with_openai(audio_file_path: str, api_key: str) -> str:
    import openai
    openai.api_key = api_key
    with open(audio_file_path, 'rb') as af:
        resp = openai.Audio.transcribe('whisper-1', af)
    return resp['text']

def transcribe_with_local_whisper(audio_file_path: str) -> str:
    import whisper
    m = whisper.load_model('small')
    r = m.transcribe(audio_file_path)
    return r['text']

def call_llm_for_clarity_and_focus(transcript: str, api_key: str) -> Dict:
    import openai, json
    openai.api_key = api_key
    prompt = (
        "You are an assistant that evaluates spoken communication transcript.\n"
        "Given the transcript below, provide a JSON object with two fields:\n"
        "1) clarity_score — numeric 0-100.\n"
        "2) communication_focus — single concise sentence.\n"
        "Return only valid JSON.\n\n"
        f"Transcript:\n" + transcript[:4000]
    )
    resp = openai.ChatCompletion.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0.0,
        max_tokens=300,
    )
    txt = resp['choices'][0]['message']['content'].strip()
    m = re.search(r'\{[\s\S]*\}', txt)
    if not m:
        score = 70.0
        focus = transcript.strip().split('\n')[0][:200]
        return {'clarity_score': score, 'communication_focus': focus, 'raw': txt}
    return json.loads(m.group(0))

def heuristic_clarity_score(transcript: str) -> float:
    fillers = ['um', 'uh', 'you know', 'like', 'i mean', 'so', 'actually']
    low = transcript.lower()
    filler_count = sum(low.count(f) for f in fillers)
    words = len(re.findall(r"\w+", transcript))
    filler_rate = filler_count / max(1, words)
    punct = len(re.findall(r'[\.!?]', transcript))
    punct_rate = punct / max(1, words)
    score = 80 - (filler_rate * 200) + (punct_rate * 50)
    return max(0, min(100, score))

def process_video_url(url: str, use_local_whisper: bool=False) -> Dict:
    tmpdir = tempfile.mkdtemp()
    wav_path = os.path.join(tmpdir, 'audio.wav')

    if 'youtube.com' in url or 'youtu.be' in url:
        outtmpl = os.path.join(tmpdir, 'audio.%(ext)s')
        wav_path = download_audio_from_youtube(url, outtmpl)
    elif url.endswith('.mp4') or url.startswith('http'):
        try:
            wav_path = extract_audio_from_mp4_url(url)
        except Exception:
            outtmpl = os.path.join(tmpdir, 'audio.%(ext)s')
            wav_path = download_audio_from_youtube(url, outtmpl)

    api_key = os.environ.get('OPENAI_API_KEY')
    if use_local_whisper:
        transcript = transcribe_with_local_whisper(wav_path)
    else:
        if api_key:
            transcript = transcribe_with_openai(wav_path, api_key)
        else:
            transcript = transcribe_with_local_whisper(wav_path)

    notes = ''
    if api_key:
        try:
            llm_out = call_llm_for_clarity_and_focus(transcript, api_key)
            clarity = float(llm_out.get('clarity_score', heuristic_clarity_score(transcript)))
            focus = llm_out.get('communication_focus', transcript.strip().split('\n')[0][:200])
        except Exception as e:
            clarity = heuristic_clarity_score(transcript)
            focus = transcript.strip().split('\n')[0][:200]
            notes = f'LLM analysis failed: {e}'
    else:
        clarity = heuristic_clarity_score(transcript)
        focus = transcript.strip().split('\n')[0][:200]
        notes = 'No OPENAI_API_KEY set; heuristic used.'

    return {
        'clarity_score': float(clarity),
        'communication_focus': focus,
        'transcript': transcript,
        'notes': notes,
    }
