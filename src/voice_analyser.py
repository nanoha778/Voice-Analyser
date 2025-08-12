# -*- coding: utf-8 -*-
"""
voice_analyser.py
- src/ に置く
- input と output は src の1つ上の階層にある
- output/YYYY-MM-DD/ファイル名/ に出力
"""

import os
import json
import warnings
import datetime
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pydub import AudioSegment
import parselmouth

warnings.filterwarnings("ignore")

# ===== パス設定 =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # src/
ROOT_DIR = os.path.dirname(BASE_DIR)  # src の1つ上
INPUT_DIR = os.path.join(ROOT_DIR, "input")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_latest_audio_file(directory: str):
    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith((".mp3", ".m4a", ".wav"))
    ]
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def convert_to_wav(input_path: str) -> str:
    base, ext = os.path.splitext(input_path)
    ext = ext.lower()
    if ext == ".wav":
        return input_path
    output_path = base + "_converted.wav"
    if ext == ".mp3":
        audio = AudioSegment.from_mp3(input_path)
    elif ext == ".m4a":
        audio = AudioSegment.from_file(input_path, format="m4a")
    else:
        return input_path
    audio.export(output_path, format="wav")
    return output_path


def trim_silence(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    return librosa.effects.trim(y, top_db=top_db)[0]


def get_formants_praat(wav_path: str):
    snd = parselmouth.Sound(wav_path)
    formant = snd.to_formant_burg(time_step=0.01)
    f1s, f2s, f3s = [], [], []
    for t in np.arange(0, snd.duration, 0.01):
        f1 = formant.get_value_at_time(1, t)
        f2 = formant.get_value_at_time(2, t)
        f3 = formant.get_value_at_time(3, t)
        if all(f is not None and not np.isnan(f) for f in (f1, f2, f3)):
            f1s.append(f1)
            f2s.append(f2)
            f3s.append(f3)
    return np.array(f1s), np.array(f2s), np.array(f3s)


def extract_features(wav_path: str):
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    y = trim_silence(y)

    duration = librosa.get_duration(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"))
    if np.all(np.isnan(f0)):
        mean_f0 = std_f0 = min_f0 = max_f0 = f0_range = None
        voiced_ratio = 0
    else:
        mean_f0 = float(np.nanmean(f0))
        std_f0 = float(np.nanstd(f0))
        min_f0 = float(np.nanmin(f0))
        max_f0 = float(np.nanmax(f0))
        f0_range = float(max_f0 - min_f0)
        voiced_ratio = float(np.count_nonzero(~np.isnan(f0)) / len(f0))

    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    spectrum = np.mean(S, axis=1)
    peak_indices = spectrum.argsort()[-10:][::-1]
    formant_peaks = sorted([freqs[i] for i in peak_indices if freqs[i] < 4000])[:5]

    F1s, F2s, F3s = get_formants_praat(wav_path)

    result = {
        "基本情報": {
            "duration_sec": round(duration, 2),
            "voiced_ratio": round(voiced_ratio, 3),
            "sample_rate": sr,
        },
        "ピッチ関連": {
            "mean_f0_Hz": mean_f0,
            "std_f0_Hz": std_f0,
            "min_f0_Hz": min_f0,
            "max_f0_Hz": max_f0,
            "f0_range_Hz": f0_range,
        },
        "スペクトル・声質": {
            "rms_mean": float(np.mean(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "spectral_rolloff_mean": float(np.mean(rolloff)),
            "spectral_flatness_mean": float(np.mean(flatness)),
        },
        "フォルマント": {
            "formant_peaks_Hz": [round(float(f), 1) for f in formant_peaks],
            "F1_mean": float(np.mean(F1s)) if F1s.size else None,
            "F2_mean": float(np.mean(F2s)) if F2s.size else None,
            "F3_mean": float(np.mean(F3s)) if F3s.size else None,
        },
        "MFCC特徴": {
            "mfcc_mean_values": [round(float(np.mean(m)), 2) for m in mfccs],
        },
    }

    return result, y, sr, f0, rms, S, spectrum, freqs, mfccs, F1s, F2s


def generate_visual(y, sr, f0, rms, S, spectrum, freqs, mfccs, output_path):
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    plt.figure(figsize=(12, 18))

    plt.subplot(6, 1, 1)
    plt.plot(librosa.times_like(f0, sr=sr), f0, label="F0")
    plt.xlabel("Time (s)")
    plt.ylabel("Pitch (Hz)")
    plt.title("Fundamental Frequency (Pitch)")
    plt.grid(True)

    plt.subplot(6, 1, 2)
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="log")
    plt.title("Spectrogram (dB)")
    plt.colorbar(format="%+2.0f dB")

    plt.subplot(6, 1, 3)
    plt.plot(librosa.times_like(rms, sr=sr), rms, label="RMS Energy")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Loudness (RMS Energy)")
    plt.grid(True)

    plt.subplot(6, 1, 4)
    plt.plot(np.linspace(0, len(y) / sr, num=len(y)), y, alpha=0.6)
    plt.title("Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")

    plt.subplot(6, 1, 5)
    plt.plot(freqs, spectrum)
    plt.title("Average Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")

    plt.subplot(6, 1, 6)
    librosa.display.specshow(mfccs, x_axis="time", sr=sr)
    plt.colorbar()
    plt.title("MFCCs")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_formant_scatter(F1s, F2s, output_path):
    if F1s.size == 0 or F2s.size == 0:
        print("⚠️ フォルマント散布図を描画できるデータがありません。")
        return
    plt.figure(figsize=(6, 6))
    plt.scatter(F2s, F1s, alpha=0.4, s=12)
    plt.xlabel("F2 (Hz)")
    plt.ylabel("F1 (Hz)")
    plt.title("Formant Scatter (F1-F2) [Praat/parselmouth]")
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


if __name__ == "__main__":
    latest_file = get_latest_audio_file(INPUT_DIR)
    if not latest_file:
        print("⚠️ input フォルダに音声ファイルが見つかりません！")
        exit()

    print(f"📂 入力ファイル: {latest_file}")
    wav_file = convert_to_wav(latest_file)
    print(f"🎧 分析対象: {wav_file}")

    # 実行日ディレクトリとファイル名ディレクトリを作成
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    file_name = os.path.splitext(os.path.basename(latest_file))[0]
    output_subdir = os.path.join(OUTPUT_DIR, today_str, file_name)
    os.makedirs(output_subdir, exist_ok=True)

    try:
        result, y, sr, f0, rms, S, spectrum, freqs, mfccs, F1s, F2s = extract_features(wav_file)
    except Exception as e:
        print(f"❌ 分析中にエラーが発生しました: {e}")
        exit()

    result_path = os.path.join(output_subdir, "voice_analysis.txt")
    img_path = os.path.join(output_subdir, "voice_visuals.png")
    formant_img_path = os.path.join(output_subdir, "formant_scatter.png")

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    generate_visual(y, sr, f0, rms, S, spectrum, freqs, mfccs, img_path)
    save_formant_scatter(F1s, F2s, formant_img_path)

    print(f"✅ 分析結果: {result_path}")
    print(f"✅ 可視化画像: {img_path}")
    print(f"✅ フォルマント散布図: {formant_img_path}")
