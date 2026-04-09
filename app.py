import io
import wave
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="AWG Frequency Sequence Simulator", layout="wide")

DEFAULT_FREQS = [665, 727, 729, 741, 788, 791, 801, 881, 4999, 5001, 9999, 10001]


def parse_freq_text(freq_text: str) -> list[int]:
    parts = freq_text.replace("、", ",").replace("\n", ",").split(",")
    freqs = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        val = int(float(p))
        freqs.append(val)
    return freqs


def build_pair_sequence(freqs: list[int]) -> list[tuple[int, int]]:
    freqs_sorted = sorted(freqs)
    return [(freqs_sorted[i], freqs_sorted[i + 1]) for i in range(len(freqs_sorted) - 1)]


def generate_mixed_tone(
    f1: float,
    f2: float,
    duration_sec: float,
    sample_rate: int,
    amplitude: float,
) -> np.ndarray:
    n = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    signal = amplitude * (
        0.5 * np.sin(2 * np.pi * f1 * t) +
        0.5 * np.sin(2 * np.pi * f2 * t)
    )
    return signal.astype(np.float32)


def generate_silence(duration_sec: float, sample_rate: int) -> np.ndarray:
    n = int(sample_rate * duration_sec)
    return np.zeros(n, dtype=np.float32)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(audio)) if len(audio) > 0 else 0.0
    if peak > 0:
        audio = audio / peak * 0.95
    return audio.astype(np.float32)


def make_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    audio_int16 = (audio * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return buffer.getvalue()


def make_schedule_df(
    pairs: list[tuple[int, int]],
    step_sec: float,
    pause_sec: float,
) -> pd.DataFrame:
    rows = []
    current_time = 0.0

    for idx, (f1, f2) in enumerate(pairs, start=1):
        start_sec = current_time
        end_sec = current_time + step_sec
        rows.append(
            {
                "step": idx,
                "freq_1_hz": f1,
                "freq_2_hz": f2,
                "duration_sec": step_sec,
                "pause_after_sec": pause_sec if idx < len(pairs) else 0.0,
                "start_sec": start_sec,
                "end_sec": end_sec,
            }
        )
        current_time = end_sec
        if idx < len(pairs):
            current_time += pause_sec

    return pd.DataFrame(rows)


def build_full_audio(
    pairs: list[tuple[int, int]],
    step_sec: float,
    pause_sec: float,
    sample_rate: int,
    amplitude: float,
) -> np.ndarray:
    parts = []

    for idx, (f1, f2) in enumerate(pairs):
        parts.append(generate_mixed_tone(f1, f2, step_sec, sample_rate, amplitude))
        if idx < len(pairs) - 1 and pause_sec > 0:
            parts.append(generate_silence(pause_sec, sample_rate))

    if not parts:
        return np.array([], dtype=np.float32)

    audio = np.concatenate(parts)
    return normalize_audio(audio)


def plot_preview_wave(f1: float, f2: float, sample_rate: int, amplitude: float):
    preview_sec = 0.01
    signal = generate_mixed_tone(f1, f2, preview_sec, sample_rate, amplitude)
    t = np.linspace(0, preview_sec, len(signal), endpoint=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, signal)
    ax.set_title(f"Preview Waveform: {f1} Hz + {f2} Hz")
    ax.set_xlabel("Time (sec)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)


def plot_schedule(df: pd.DataFrame):
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    x = df["step"]
    ax.plot(x, df["freq_1_hz"], marker="o", label="freq_1_hz")
    ax.plot(x, df["freq_2_hz"], marker="o", label="freq_2_hz")
    ax.set_title("Frequency Pair Schedule")
    ax.set_xlabel("Step")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xticks(df["step"])
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)


st.title("AWG Frequency Sequence Simulator")
st.caption("周波数シーケンスを可視化・合成するためのシミュレータです。")

with st.sidebar:
    st.header("Settings")

    freq_text = st.text_area(
        "Frequency list",
        value="665, 727, 729, 741, 788, 791, 801, 881, 4999, 5001, 9999, 10001",
        height=180,
    )

    sort_input = st.checkbox("Sort ascending before pairing", value=True)

    step_duration_sec = st.number_input(
        "Step duration (sec)",
        min_value=1.0,
        max_value=1800.0,
        value=180.0,
        step=1.0,
    )

    pause_duration_sec = st.number_input(
        "Pause duration between steps (sec)",
        min_value=0.0,
        max_value=600.0,
        value=0.0,
        step=0.5,
    )

    sample_rate = st.selectbox("Sample rate", [22050, 44100, 48000], index=1)

    amplitude = st.slider(
        "Amplitude",
        min_value=0.05,
        max_value=1.0,
        value=0.4,
        step=0.05,
    )

    build_audio = st.checkbox("Generate WAV audio", value=True)

try:
    freqs = parse_freq_text(freq_text)
    if len(freqs) < 2:
        st.error("周波数は2つ以上入れてください。")
        st.stop()
except Exception as e:
    st.error(f"周波数の読み取りに失敗しました: {e}")
    st.stop()

if sort_input:
    freqs = sorted(freqs)

pairs = build_pair_sequence(freqs)
schedule_df = make_schedule_df(pairs, step_duration_sec, pause_duration_sec)

total_steps = len(pairs)
total_duration_sec = schedule_df["duration_sec"].sum() + schedule_df["pause_after_sec"].sum()

col1, col2, col3 = st.columns(3)
col1.metric("Input frequencies", len(freqs))
col2.metric("Steps", total_steps)
col3.metric("Total duration", f"{total_duration_sec/60:.2f} min")

st.subheader("Frequency List")
st.write(freqs)

st.subheader("Pairing Rule")
st.code(
    "\n".join([f"Step {i+1}: {f1} + {f2}" for i, (f1, f2) in enumerate(pairs)]),
    language="text",
)

st.subheader("Schedule Table")
st.dataframe(schedule_df, use_container_width=True)

csv_bytes = schedule_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Download schedule CSV",
    data=csv_bytes,
    file_name="awg_schedule.csv",
    mime="text/csv",
)

st.subheader("Schedule Plot")
plot_schedule(schedule_df)

st.subheader("Wave Preview")
preview_index = st.slider("Preview step", 1, len(pairs), 1)
pf1, pf2 = pairs[preview_index - 1]
plot_preview_wave(pf1, pf2, sample_rate, amplitude)

if build_audio:
    st.subheader("Audio Build")

    with st.spinner("Generating WAV..."):
        full_audio = build_full_audio(
            pairs=pairs,
            step_sec=step_duration_sec,
            pause_sec=pause_duration_sec,
            sample_rate=sample_rate,
            amplitude=amplitude,
        )
        wav_bytes = make_wav_bytes(full_audio, sample_rate)

    st.success("WAV generated.")
    st.audio(wav_bytes, format="audio/wav")
    st.download_button(
        "Download WAV",
        data=wav_bytes,
        file_name="awg_sequence.wav",
        mime="audio/wav",
    )

st.subheader("Notes")
st.markdown(
    """
- 周波数は昇順に並べて、隣接2つを同時に重ねています。
- 例: `665+727 -> 727+729 -> 729+741 ...`
- 初期値は 1ステップ180秒、休止0秒です。
- 9999Hz や 10001Hz は再生機器によっては正確に出にくいことがあります。
"""
)
