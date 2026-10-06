import base64
import glob
import gzip
import json
import math
import os
import time
from functools import lru_cache
from subprocess import CalledProcessError, run

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import tiktoken
from huggingface_hub import hf_hub_download, snapshot_download

class Tokenizer:
    def __init__(self):
        base_path = os.path.dirname(os.path.abspath(__file__))
        path_tok = os.path.join(base_path, 'multilingual.tiktoken')
        if not os.path.exists(path_tok):
            path_tok = hf_hub_download(repo_id='JosefAlbers/whisper', filename='multilingual.tiktoken', cache_dir=base_path)
        with open(path_tok) as f:
            ranks = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in f if line)}
        n_vocab = len(ranks)
        specials = ["<|endoftext|>", "<|startoftranscript|>", *[f"<|_{lang}|>" for lang in range(100)], "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>", *[f"<|{i * 0.02:.2f}|>" for i in range(1501)]]
        special_tokens = {k:(n_vocab+i) for i,k in enumerate(specials)}
        self.encoding = tiktoken.Encoding(name='jj', explicit_n_vocab=n_vocab + len(special_tokens), pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", mergeable_ranks=ranks, special_tokens=special_tokens)
    def encode(self, lot):
        if isinstance(lot, str):
            lot = [lot]
        return [self.encoding.encode(t, allowed_special='all') for t in lot]
    def decode(self, lol):
        if isinstance(lol[0], int):
            lol = [lol]
        return [self.encoding.decode(l) for l in lol]

LANGUAGES_KEYS = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
    "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
    "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
    "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
    "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
    "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"
]

EOT_TOKEN = 50257
SOT_TOKEN = 50258
TRANSCRIBE_TOKEN = 50360
STARTOFPREV_TOKEN = 50362
NO_SPEECH_TOKEN = 50363
NO_TIMESTAMPS_TOKEN = 50364
TIMESTAMP_BEGIN_TOKEN = 50365
N_FRAMES = 3000
MAX_PROMPT_TOKENS = 223
MIN_CHUNK_FRAMES = 2000
MIN_TAIL_FRAMES = 200
SPLIT_SMOOTH_FRAMES = 20
# Above this the text is a repetition loop. Normal dictation stays below ~2.6 (Whisper uses 2.4).
MAX_COMPRESSION_RATIO = 3.0
FALLBACK_TEMPERATURE = 0.4


def compression_ratio(text):
    text_bytes = text.encode("utf-8")
    if not text_bytes:
        return 0.0
    return len(text_bytes) / max(1, len(gzip.compress(text_bytes)))

def load_audio(file, sr=16000):
    try:
        out = run(["ffmpeg", "-nostdin", "-threads", "0", "-i", file, "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    except CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e
    return mx.array(np.frombuffer(out, np.int16)).flatten().astype(mx.float32) / 32768.0

@lru_cache(maxsize=None)
def mel_filters(n_mels):
    base_path = os.path.dirname(os.path.abspath(__file__))
    path_mel = os.path.join(base_path, "mel_filters.npz")
    if not os.path.exists(path_mel):
        raise RuntimeError(
            "Missing mel_filters.npz. This runtime expects mel_filters.npz to be packaged alongside whisper_turbo.py."
        )
    return mx.load(path_mel)[f"mel_{n_mels}"]

@lru_cache(maxsize=None)
def hanning(n_fft):
    return mx.array(np.hanning(n_fft + 1)[:-1])

@lru_cache(maxsize=None)
def stft(x, window, nperseg=400, noverlap=160, nfft=None, axis=-1, pad_mode="reflect"):
    if nfft is None:
        nfft = nperseg
    if noverlap is None:
        noverlap = nfft // 4
    def _pad(x, padding, pad_mode="constant"):
        if pad_mode == "constant":
            return mx.pad(x, [(padding, padding)])
        elif pad_mode == "reflect":
            prefix = x[1 : padding + 1][::-1]
            suffix = x[-(padding + 1) : -1][::-1]
            return mx.concatenate([prefix, x, suffix])
        else:
            raise ValueError(f"Invalid pad_mode {pad_mode}")
    padding = nperseg // 2
    x = _pad(x, padding, pad_mode)
    strides = [noverlap, 1]
    t = (x.size - nperseg + noverlap) // noverlap
    shape = [t, nfft]
    x = mx.as_strided(x, shape=shape, strides=strides)
    return mx.fft.rfft(x * window)

def log_mel_spectrogram(audio, n_mels=128, padding=480000):
    if isinstance(audio, str):
        audio = load_audio(audio)
    elif not isinstance(audio, mx.array):
        audio = mx.array(audio)
    if padding > 0:
        audio = mx.pad(audio, (0, padding))
    window = hanning(400)
    freqs = stft(audio, window, nperseg=400, noverlap=160)
    magnitudes = freqs[:-1, :].abs().square()
    filters = mel_filters(n_mels)
    mel_spec = magnitudes @ filters.T
    log_spec = mx.maximum(mel_spec, 1e-10).log10()
    log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec

def sinusoids(length, channels, max_timescale=10000):
    assert channels % 2 == 0
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = mx.exp(-log_timescale_increment * mx.arange(channels // 2))
    scaled_time = mx.arange(length)[:, None] * inv_timescales[None, :]
    return mx.concatenate([mx.sin(scaled_time), mx.cos(scaled_time)], axis=1)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.n_head = n_head
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
    def __call__(self, x, xa=None, mask=None, kv_cache=None):
        q = self.q_proj(x)
        if xa is None:
            k = self.k_proj(x)
            v = self.v_proj(x)
            if kv_cache is not None:
                k = mx.concatenate([kv_cache[0], k], axis=1)
                v = mx.concatenate([kv_cache[1], v], axis=1)
        elif kv_cache is None:
            k = self.k_proj(xa)
            v = self.v_proj(xa)
        else:
            k, v = kv_cache
        wv, qk = self.qkv_attention(q, k, v, mask)
        return self.out_proj(wv), (k, v), qk

    def qkv_attention(self, q, k, v, mask=None):
        n_batch, n_ctx, n_state = q.shape
        scale = (n_state // self.n_head) ** -0.25
        q = q.reshape(*q.shape[:2], self.n_head, -1).transpose(0, 2, 1, 3) * scale
        k = k.reshape(*k.shape[:2], self.n_head, -1).transpose(0, 2, 3, 1) * scale
        v = v.reshape(*v.shape[:2], self.n_head, -1).transpose(0, 2, 1, 3)
        qk = q @ k
        if mask is not None:
            qk = qk + mask[:n_ctx, :n_ctx]
        w = mx.softmax(qk, axis=-1)
        out = (w @ v).transpose(0, 2, 1, 3)
        out = out.reshape(n_batch, n_ctx, n_state)
        return out, qk

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, cross_attention=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.encoder_attn = MultiHeadAttention(d_model, n_head) if cross_attention else None
        self.encoder_attn_layer_norm = nn.LayerNorm(d_model) if cross_attention else None
        n_mlp = d_model * 4
        self.fc1 = nn.Linear(d_model, n_mlp)
        self.fc2 = nn.Linear(n_mlp, d_model)
        self.final_layer_norm = nn.LayerNorm(d_model)
    def __call__(self, x, xa=None, mask=None, kv_cache=None):
        kv, cross_kv = kv_cache if kv_cache else (None, None)
        y, kv, _ = self.self_attn(self.self_attn_layer_norm(x), mask=mask, kv_cache=kv)
        x += y
        cross_qk = None
        if self.encoder_attn:
            y, cross_kv, cross_qk = self.encoder_attn(self.encoder_attn_layer_norm(x), xa, kv_cache=cross_kv)
            x += y
        x = x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))
        return x, (kv, cross_kv), cross_qk

class AudioEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.conv1 = nn.Conv1d(cfg['num_mel_bins'], cfg['d_model'], kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cfg['d_model'], cfg['d_model'], kernel_size=3, stride=2, padding=1)
        self._positional_embedding = sinusoids(cfg['max_source_positions'], cfg['d_model']).astype(mx.float16)
        self.layers = [ResidualAttentionBlock(cfg['d_model'], cfg['encoder_attention_heads']) for _ in range(cfg['encoder_layers'])]
        self.layer_norm = nn.LayerNorm(cfg['d_model'])
    def __call__(self, x):
        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = x + self._positional_embedding
        for block in self.layers:
            x, _, _ = block(x)
        x = self.layer_norm(x)
        return x

class TextDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg['vocab_size'], cfg['d_model'])
        self.positional_embedding = mx.zeros((cfg['max_target_positions'], cfg['d_model']))
        self.layers = [ResidualAttentionBlock(cfg['d_model'], cfg['decoder_attention_heads'], cross_attention=True) for _ in range(cfg['decoder_layers'])]
        self.layer_norm = nn.LayerNorm(cfg['d_model'])
        self._mask = nn.MultiHeadAttention.create_additive_causal_mask(cfg['max_target_positions']).astype(mx.float16)
    def __call__(self, x, xa, kv_cache=None):
        offset = kv_cache[0][0][0].shape[1] if kv_cache else 0
        x = self.embed_tokens(x) + self.positional_embedding[offset : offset + x.shape[-1]]
        if kv_cache is None:
            kv_cache = [None] * len(self.layers)
        cross_qk = [None] * len(self.layers)
        for e, block in enumerate(self.layers):
            x, kv_cache[e], cross_qk[e] = block(x, xa, mask=self._mask, kv_cache=kv_cache[e])
        x = self.layer_norm(x)
        return self.embed_tokens.as_linear(x), kv_cache, cross_qk

class Whisper(nn.Module):
    def __init__(self, cfg):
        self.encoder = AudioEncoder(cfg)
        self.decoder = TextDecoder(cfg)
    def __call__(self, mel, txt):
        return self.decoder(txt, self.encoder(mel))[0]
    def encode(self, mel):
        return self.encoder(mel)
    def decode(self, txt, mel, kv_cache):
        return self.decoder(txt, mel, kv_cache)

class Transcriber(nn.Module):
    def __init__(self, cfg):
        self.model = Whisper(cfg)
        self.tokenizer = Tokenizer()
        self.len_sot = 0

    def __call__(
        self,
        path_audio,
        lang="auto",
        any_lang=None,
        quick=False,
        without_timestamps=True,
        initial_prompt=None,
        allowed_languages=None,
        condition_on_previous_text=True,
    ):
        if isinstance(path_audio, str):
            path_audio = load_audio(path_audio)
        n_content_frames = max(1, math.ceil(len(path_audio) / 160))
        raw = log_mel_spectrogram(path_audio).astype(mx.float16)
        
        # Backward compatibility for any_lang boolean
        if any_lang is not None:
             if any_lang:
                 lang = "auto"
             else:
                 lang = "en"

        detected_lang = None
        if lang == "auto" or lang is None:
            lang = self.detect_language(raw, allowed_languages)
            detected_lang = lang

        if lang not in LANGUAGES_KEYS:
             print(f"Warning: Language '{lang}' not found, defaulting to English.")
             lang = "en"
        
        lang_idx = LANGUAGES_KEYS.index(lang)
        lang_token = 50259 + lang_idx
        timestamp_mode_token = NO_TIMESTAMPS_TOKEN if without_timestamps else TIMESTAMP_BEGIN_TOKEN
        sot = mx.array([[SOT_TOKEN, lang_token, TRANSCRIBE_TOKEN, timestamp_mode_token]])

        self.len_sot = sot.shape[-1]
        if quick:
            txt, avg_logprob, no_speech_prob = self.parallel(raw, sot, without_timestamps=without_timestamps)
        else:
            txt, avg_logprob, no_speech_prob = self.recurrent(
                raw,
                sot,
                n_content_frames,
                without_timestamps=without_timestamps,
                initial_prompt=initial_prompt,
                condition_on_previous_text=condition_on_previous_text,
            )

        return {
            "text": txt,
            "avg_logprob": avg_logprob,
            "language": lang,
            "no_speech_prob": no_speech_prob,
            "compression_ratio": compression_ratio(txt),
        }

    def detect_language(self, raw, allowed_languages=None):
        # Take first 30s (3000 frames) or less
        length = min(len(raw), 3000)
        segment = raw[:length][None] # (1, T, 128)
        
        # Encode
        audio_features = self.model.encode(segment)
        
        # Decode [SOT]
        sot = mx.array([[SOT_TOKEN]])
        logits, _, _ = self.model.decode(txt=sot, mel=audio_features, kv_cache=None)
        
        # logits: (1, 1, vocab) -> Take last token logits
        last_logits = logits[0, -1, :]
        
        # Languages are 50259 to 50358 (100 tokens)
        # Slice to get only language tokens
        lang_logits = last_logits[50259:50359]
        allowed = [code for code in (allowed_languages or []) if code in LANGUAGES_KEYS]
        if allowed:
            allowed_mask = mx.array([code in allowed for code in LANGUAGES_KEYS])
            lang_logits = mx.where(allowed_mask, lang_logits, -float("inf"))
        best_lang_idx = mx.argmax(lang_logits).item()
        
        return LANGUAGES_KEYS[best_lang_idx]

    def _chunk_bounds(self, raw, n_content_frames):
        # Split long audio at the quietest point late in each 30s window instead of
        # cutting mid-word at exactly 30s.
        n_content_frames = min(n_content_frames, raw.shape[0])
        if n_content_frames <= N_FRAMES:
            return [(0, n_content_frames)]
        loudness = np.array(raw[:n_content_frames].astype(mx.float32).mean(axis=1))
        kernel = np.ones(SPLIT_SMOOTH_FRAMES) / SPLIT_SMOOTH_FRAMES
        loudness = np.convolve(loudness, kernel, mode="same")
        bounds, start = [], 0
        while n_content_frames - start > N_FRAMES:
            lo = start + MIN_CHUNK_FRAMES
            hi = min(start + N_FRAMES, n_content_frames - MIN_TAIL_FRAMES)
            end = lo + int(np.argmin(loudness[lo:hi])) if hi > lo else start + N_FRAMES
            bounds.append((start, end))
            start = end
        bounds.append((start, n_content_frames))
        return bounds

    def _prompted_sot(self, sot, prompt_tokens):
        if not prompt_tokens:
            return sot
        prompt = mx.array([[STARTOFPREV_TOKEN, *prompt_tokens[-MAX_PROMPT_TOKENS:]]], dtype=sot.dtype)
        return mx.concatenate([prompt, sot], axis=-1)

    def _decode_chunk(self, mel, sot, prompt_tokens, without_timestamps, temperature=0.0):
        txt = self._prompted_sot(sot, prompt_tokens)
        self.len_sot = txt.shape[-1]
        piece, logprob, no_speech_prob = self.step(mel, txt, without_timestamps=without_timestamps, temperature=temperature)
        tokens = [t for t in piece.astype(mx.int32).tolist()[0] if t < EOT_TOKEN]
        return tokens, logprob, no_speech_prob, piece.shape[1]

    def _decode_chunk_with_fallback(self, mel, sot, prompt_tokens, initial_tokens, without_timestamps):
        # Prompts (glossary, previous text) can push greedy decoding into repetition loops
        # ("TOOL.md, TOOL.md, ..."). Retry with less prompt, then with sampling, like Whisper's
        # compression-ratio fallback, and keep the least repetitive result.
        attempts = [(prompt_tokens, 0.0)]
        if initial_tokens and initial_tokens != prompt_tokens:
            attempts.append((initial_tokens, 0.0))
        if prompt_tokens:
            attempts.append(([], 0.0))
        attempts.append(([], FALLBACK_TEMPERATURE))
        best = None
        for tokens_prompt, temperature in attempts:
            result = self._decode_chunk(mel, sot, tokens_prompt, without_timestamps, temperature=temperature)
            ratio = compression_ratio(self.tokenizer.decode(result[0])[0]) if result[0] else 0.0
            if best is None or ratio < best[0]:
                best = (ratio, result)
            if ratio <= MAX_COMPRESSION_RATIO:
                break
        return best[1]

    def recurrent(
        self,
        raw,
        sot,
        n_content_frames,
        without_timestamps=True,
        initial_prompt=None,
        condition_on_previous_text=True,
    ):
        initial_tokens = self.tokenizer.encode(" " + initial_prompt.strip())[0] if initial_prompt and initial_prompt.strip() else []
        pad_frame = raw[-1:]
        all_tokens = []
        total_logprob = 0.0
        total_tokens = 0
        max_no_speech_prob = 0.0

        for start, end in self._chunk_bounds(raw, n_content_frames):
            mel = raw[start:end]
            if mel.shape[0] < N_FRAMES:
                mel = mx.concatenate([mel, mx.repeat(pad_frame, N_FRAMES - mel.shape[0], axis=0)], axis=0)
            mel = mel[None]

            # Truncate previous text, never the glossary, when the prompt is too long.
            previous_budget = MAX_PROMPT_TOKENS - len(initial_tokens)
            previous_tokens = all_tokens[-previous_budget:] if condition_on_previous_text and previous_budget > 0 else []
            prompt_tokens = initial_tokens + previous_tokens
            tokens, logprob, no_speech_prob, n_decoded = self._decode_chunk_with_fallback(
                mel, sot, prompt_tokens, initial_tokens, without_timestamps
            )

            all_tokens.extend(tokens)
            # Kept on the historical scale that ASR_*_THRESHOLD values were tuned against.
            total_logprob += logprob
            total_tokens += n_decoded
            max_no_speech_prob = max(max_no_speech_prob, no_speech_prob or 0.0)

        avg_logprob = total_logprob / max(1, total_tokens)
        text = self.tokenizer.decode(all_tokens)[0] if all_tokens else ""
        return text.strip(), avg_logprob, max_no_speech_prob

    def parallel(self, raw, sot, without_timestamps=True):
        raw = raw[:(raw.shape[0]//3000)*3000].reshape(-1, 3000, 128)
        assert raw.shape[0] < 360
        sot = mx.repeat(sot, raw.shape[0], 0)
        new_tok, avg_logprob, no_speech_prob = self.step(
            raw,
            sot,
            without_timestamps=without_timestamps,
        )

        if without_timestamps:
            new_tok = [i for i in sum(new_tok.astype(mx.int32).tolist(), []) if i < EOT_TOKEN]
            return self.tokenizer.decode(new_tok)[0], avg_logprob, no_speech_prob
        
        arg_hop = mx.argmax(new_tok, axis=-1).tolist()
        new_tok = [i[:a] for i,a in zip(new_tok.astype(mx.int32).tolist(),arg_hop)]
        new_tok = [i for i in sum(new_tok, []) if i < EOT_TOKEN]
        return self.tokenizer.decode(new_tok)[0], avg_logprob, no_speech_prob

    def step(self, mel, txt, without_timestamps=True, temperature=0.0):
        mel = self.model.encode(mel)
        kv_cache = None
        B = mel.shape[0]
        new_tok = mx.zeros((B,0), dtype=mx.int32)
        goon = mx.ones((B,1), dtype=mx.bool_)
        
        accumulated_logprob = 0.0
        token_count = 0
        no_speech_prob = None
        
        for i in range(449-self.len_sot):
            logits, kv_cache, _ = self.model.decode(txt=txt, mel=mel, kv_cache=kv_cache)
            next_logits = logits[:,-1,:]

            raw_logprobs = nn.log_softmax(next_logits, axis=-1)
            if no_speech_prob is None:
                no_speech_prob = mx.mean(mx.exp(raw_logprobs[:, NO_SPEECH_TOKEN])).item()

            if without_timestamps:
                special_mask = mx.arange(next_logits.shape[-1]) >= SOT_TOKEN
                next_logits = mx.where(special_mask[None, :], -float("inf"), next_logits)
            
            # Calculate logprobs
            logprobs = nn.log_softmax(next_logits, axis=-1)
            
            if temperature > 0:
                txt = mx.random.categorical(next_logits / temperature, axis=-1)[:, None].astype(mx.int32) * goon
            else:
                txt = mx.argmax(next_logits, axis=-1, keepdims=True) * goon
            mx.eval(txt)
            
            # Logprob of the selected token
            selected_logprob = mx.take_along_axis(logprobs, txt, axis=-1)[:, 0]
            accumulated_logprob += mx.mean(selected_logprob).item()
            token_count += 1
            
            goon *= (txt != EOT_TOKEN)
            new_tok = mx.concatenate([new_tok, txt], axis=-1)
            if goon.sum() <= 0:
                break
                
        avg = accumulated_logprob / max(1, token_count)
        return new_tok, avg, no_speech_prob

MODEL_CACHE = None

DEFAULT_MODEL_REPO = 'openai/whisper-large-v3-turbo'

def load_model(repo_id=None):
    global MODEL_CACHE
    if MODEL_CACHE is not None:
        return MODEL_CACHE

    repo_id = repo_id or os.getenv('WHISPER_MLX_MODEL') or DEFAULT_MODEL_REPO
    path_hf = snapshot_download(repo_id=repo_id, allow_patterns=["config.json", "model.safetensors"])
    with open(f'{path_hf}/config.json', 'r') as fp:
        cfg = json.load(fp)
    weights = [(k.replace("embed_positions.weight", "positional_embedding"), v.swapaxes(1, 2) if ('conv' in k and v.ndim==3) else v) for k, v in mx.load(f'{path_hf}/model.safetensors').items()]
    model = Transcriber(cfg)
    model.load_weights(weights, strict=False)
    model.eval()
    mx.eval(model)
    MODEL_CACHE = model
    return model

def transcribe(
    path_audio=None,
    lang="auto",
    any_lang=None,
    quick=False,
    without_timestamps=True,
    initial_prompt=None,
    allowed_languages=None,
    condition_on_previous_text=True,
):
    if path_audio is None:
        return benchmark()
    model = load_model()
    return model(
        path_audio=path_audio,
        lang=lang,
        any_lang=any_lang,
        quick=quick,
        without_timestamps=without_timestamps,
        initial_prompt=initial_prompt,
        allowed_languages=allowed_languages,
        condition_on_previous_text=condition_on_previous_text,
    )

def benchmark():
    path_hf = snapshot_download(repo_id='JosefAlbers/exurb1a', allow_patterns=["*.mp3"])
    tics = {}
    for path_audio in sorted(glob.glob(f"{path_hf}/*.mp3")):
        for any_lang in [True, False]:
            for quick in [True, False]:
                tic = time.perf_counter()
                arg = f'{path_audio.split("/")[-1]} {any_lang=} {quick=}'
                print(f'--- {arg=}')
                result = transcribe(path_audio=path_audio, any_lang=any_lang, quick=quick)
                print(result["text"])
                tic = f'{(time.perf_counter() - tic):.2f}'
                print(f'{tic=}')
                tics[arg] = tic
    return tics

def fire_main():
    try:
        import fire
    except ImportError as e:
        raise RuntimeError("fire package is required for whisper_turbo CLI usage") from e
    fire.Fire(transcribe)

if __name__ == '__main__':
    fire_main()

# benchmarks:
# 0_test.mp3 any_lang=True quick=True:    0.85
# 0_test.mp3 any_lang=True quick=False:   0.75
# 0_test.mp3 any_lang=False quick=True:   0.78
# 0_test.mp3 any_lang=False quick=False:  0.77
# 1_alive.mp3 any_lang=True quick=True:   7.10
# 1_alive.mp3 any_lang=True quick=False:  7.98
# 1_alive.mp3 any_lang=False quick=True:  6.57
# 1_alive.mp3 any_lang=False quick=False: 7.98
# 2_make.mp3 any_lang=True quick=True:    7.30
# 2_make.mp3 any_lang=True quick=False:   13.30
# 2_make.mp3 any_lang=False quick=True:   6.26
# 2_make.mp3 any_lang=False quick=False:  11.10
# 3_try.mp3 any_lang=True quick=True:     8.62
# 3_try.mp3 any_lang=True quick=False:    14.79
# 3_try.mp3 any_lang=False quick=True:    7.87
# 3_try.mp3 any_lang=False quick=False:   15.21
# 4_never.mp3 any_lang=True quick=True:   11.70
# 4_never.mp3 any_lang=True quick=False:  17.70
# 4_never.mp3 any_lang=False quick=True:  10.67
# 4_never.mp3 any_lang=False quick=False: 19.48
