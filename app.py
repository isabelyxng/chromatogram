import io
import numpy as np
import streamlit as st
import plotly.graph_objects as go


# ----------------------------
# 1) Parse FASTQ-like text
# ----------------------------
def read_fastq_text(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() != ""]
    if len(lines) < 4:
        raise ValueError("Need at least 4 lines: header, sequence, '+', quality")

    header = lines[0]
    sequence = lines[1]
    plus = lines[2]
    quality_str = lines[3]

    if plus[0] != "+":
        raise ValueError("Line 3 should start with '+' (FASTQ format)")

    if len(sequence) != len(quality_str):
        raise ValueError("Sequence and quality line must have the same length")

    quality_scores = np.array([ord(c) - 33 for c in quality_str], dtype=np.int16)
    if np.any(quality_scores < 0):
        raise ValueError("Quality decoding produced negative scores (not Phred+33?)")

    return header, sequence, quality_scores


# ----------------------------
# 2) Generate traces
# ----------------------------
def generate_trace_with_qualities(sequence, quality_scores, spacing=10, peak_width=5, height_scale=1.0):
    """
    Simulate 4 traces (A/C/G/T). Peak height proportional to quality score.
    """
    sequence = sequence.upper()
    n = len(sequence)
    trace_length = n * spacing

    # use float to avoid overflow
    traces = {b: np.zeros(trace_length, dtype=np.float32) for b in "ACGT"}

    # gaussian-ish peak
    sigma = max(peak_width / 2.0, 1e-6)

    for i, (base, q) in enumerate(zip(sequence, quality_scores)):
        if base not in traces:
            continue

        peak_pos = i * spacing + spacing // 2
        peak_height = float(q) * float(height_scale)

        for j in range(-peak_width, peak_width + 1):
            idx = peak_pos + j
            if 0 <= idx < trace_length:
                height = peak_height * np.exp(-(j * j) / (2.0 * sigma * sigma))
                traces[base][idx] += height

    return traces


# ----------------------------
# 3) Plotly chromatogram
# ----------------------------
def make_plot(sequence, traces, spacing=10, show_base_labels=True, label_every=1):
    trace_length = len(sequence) * spacing
    x = np.arange(trace_length)

    base_colors = {"A": "green", "C": "blue", "G": "black", "T": "red"}

    fig = go.Figure()
    for base in "ACGT":
        fig.add_trace(
            go.Scatter(
                x=x,
                y=traces[base],
                mode="lines",
                name=base,
                line=dict(color=base_colors[base]),
            )
        )

    # optional base labels
    if show_base_labels:
        positions = []
        labels = []
        for i, b in enumerate(sequence.upper()):
            if label_every > 1 and (i % label_every != 0):
                continue
            positions.append(i * spacing + spacing // 2)
            labels.append(b)

        ymax = max(float(np.max(traces[b])) for b in "ACGT")
        fig.add_trace(
            go.Scatter(
                x=positions,
                y=[ymax * 1.05 + 1] * len(positions),
                mode="text",
                text=labels,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title="Chromatogram",
        xaxis_title="Base Points",
        yaxis_title="Simulated intensity (from Q scores)",
        height=450,
        xaxis=dict(rangeslider=dict(visible=True)),
        yaxis=dict(rangemode="tozero"),
    )
    return fig


def traces_npz_bytes(header, sequence, quality_scores, traces, spacing, peak_width, height_scale):
    bio = io.BytesIO()
    np.savez_compressed(
        bio,
        header=np.array([header]),
        sequence=np.array([sequence]),
        quality_scores=quality_scores,
        spacing=np.array([spacing]),
        peak_width=np.array([peak_width]),
        height_scale=np.array([height_scale]),
        A=traces["A"],
        C=traces["C"],
        G=traces["G"],
        T=traces["T"],
    )
    bio.seek(0)
    return bio


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Chromatogram Generator", layout="wide")
st.title("FASTQ → Simulated Chromatogram")

uploaded = st.file_uploader("Upload FASTQ-like file (.txt .fastq .fq)", type=["txt", "fastq", "fq"])

example = """@HER2-WT
CTGGCATTGGTGGGCAGGTAGGTGAGTTCCACTGGCATTGGTGGGCAGGTAGGTGAGTTCCACTGGCATTGGTGGGCAGGTAGGTGAGTTCCACTGGCATTGGTGGGCAGGTAGGTGAGTTCCA
+
NPZYJTQPZYRZXWTZRUVQSWQYWUTRKLJNPZYJTQPZYRZXWTZRUVQSWQYWUTRKLJNPZYJTQPZYRZXWTZRUVQSWQYWUTRKLJNPZYJTQPZYRZXWTZRUVQSWQYWUTRKLJ
"""

with st.expander("Or paste FASTQ-like text"):
    pasted = st.text_area("Paste here", value=example, height=160)

# Controls
c1, c2, c3, c4 = st.columns(4)
with c1:
    spacing = st.slider("Spacing", 4, 30, 10, 1)
with c2:
    peak_width = st.slider("Peak width", 1, 15, 5, 1)
with c3:
    height_scale = st.slider("Height scale", 0.5, 10.0, 1.0, 0.5)
with c4:
    label_every = st.slider("Label every N bases", 1, 50, 1, 1)

show_labels = st.checkbox("Show base letters", value=True)

text = None
if uploaded is not None:
    text = uploaded.read().decode("utf-8", errors="replace")
else:
    text = pasted

try:
    header, sequence, quality_scores = read_fastq_text(text)
except Exception as e:
    st.error(f"Parse error: {e}")
    st.stop()

st.success(f"Loaded: {header} | length={len(sequence)}")

traces = generate_trace_with_qualities(sequence, quality_scores, spacing=spacing, peak_width=peak_width, height_scale=height_scale)
fig = make_plot(sequence, traces, spacing=spacing, show_base_labels=show_labels, label_every=label_every)

st.plotly_chart(fig, use_container_width=True)

# Downloads
colL, colR = st.columns(2)

with colL:
    html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button(
        "Download interactive chromatogram (HTML)",
        data=html_bytes,
        file_name="chromatogram.html",
        mime="text/html",
        use_container_width=True,
    )

with colR:
    npz_bio = traces_npz_bytes(header, sequence, quality_scores, traces, spacing, peak_width, height_scale)
    st.download_button(
        "Download trace arrays (NPZ)",
        data=npz_bio,
        file_name="chromatogram_traces.npz",
        mime="application/octet-stream",
        use_container_width=True,
    )
