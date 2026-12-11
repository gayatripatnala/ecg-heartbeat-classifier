import os
import tempfile
from fractions import Fraction

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import wfdb
from scipy.signal import resample_poly
from wfdb import processing

KAGGLE_NAMES = ["N (normal group)", "S (supraventricular)", "V (ventricular)",
                "F (fusion)", "Q (unknown)"]
NAMES = ["N", "S", "V", "F"]
FS, PRE, POST = 360, 100, 156
MAX_SECONDS = 120


@st.cache_resource
def load_model(path):
    return keras.models.load_model(path)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def grad_cam(model, beat):
    x = tf.constant(beat[None])
    with tf.GradientTape() as tape:
        for layer in model.layers[:-1]:
            x = layer(x, training=False)
            if layer.name == "last_conv":
                conv = x
                tape.watch(conv)
        out = model.layers[-1]
        logits = tf.matmul(x, out.kernel) + out.bias
        score = logits[0, int(tf.argmax(logits[0]))]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=1, keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv, axis=2))[0].numpy()
    cam = np.interp(np.linspace(0, 1, len(beat)), np.linspace(0, 1, len(cam)), cam)
    return cam / (cam.max() + 1e-8)


def read_record(hea, dat, folder):
    """Save the two uploads and return (header, record name)."""
    stem = os.path.splitext(os.path.basename(hea.name))[0]
    dat_name = os.path.basename(dat.name)
    if dat_name != stem + ".dat":
        raise ValueError("The .hea and .dat files must have the same name.")
    for name, f in [(stem + ".hea", hea), (dat_name, dat)]:
        with open(os.path.join(folder, name), "wb") as out:
            out.write(f.getvalue())
    path = os.path.join(folder, stem)
    header = wfdb.rdheader(path)
    if set(getattr(header, "file_name", None) or []) != {dat_name}:
        raise ValueError("The header must refer only to the uploaded .dat file.")
    return header, path


def cut_beats(sig, fs):
    if fs != FS:
        ratio = Fraction(FS / fs).limit_denominator(1000)
        sig = resample_poly(sig, ratio.numerator, ratio.denominator)
    peaks = processing.xqrs_detect(sig, fs=FS, verbose=False)
    peaks = [p for p in peaks if p - PRE >= 0 and p + POST <= len(sig)]
    beats = [sig[p - PRE:p + POST] for p in peaks]
    beats = [(w - w.mean()) / (w.std() + 1e-8) for w in beats]
    return np.array(peaks), np.array(beats, "float32")[..., None]


st.title("ECG heartbeat classifier")
st.warning("Student research project. Not a medical device and not for diagnosis.")
sample_tab, upload_tab = st.tabs(["Sample beats", "Upload a recording"])

with sample_tab:
    st.caption("Model trained on Kaggle data, where patients are mixed between train and test.")
    samples = pd.read_csv("samples.csv", header=None)
    i = st.selectbox("Sample number", range(len(samples)))
    row = samples.iloc[i].to_numpy()
    beat = row[:187].astype("float32")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.arange(187) / 125, beat)
    ax.set_xlabel("Time (s)")
    show(fig)
    probs = load_model("ecg_cnn_weighted.keras").predict(beat.reshape(1, 187, 1), verbose=0)[0]
    st.subheader(f"Prediction: {KAGGLE_NAMES[int(probs.argmax())]}")
    st.write(f"Model score: {probs.max():.1%} (uncalibrated)")
    st.write(f"Dataset label: {KAGGLE_NAMES[int(row[187])]}")

with upload_tab:
    st.caption("Model trained on MIT-BIH DS1. It misses most S and F beats on new patients.")
    st.info("Use public research recordings only. Do not upload real patient data.")
    files = st.file_uploader("Choose one .hea and its .dat file", type=["hea", "dat"],
                             accept_multiple_files=True)
    by_type = {os.path.splitext(f.name)[1].lower(): f for f in files or []}
    if len(files or []) == 2 and set(by_type) == {".hea", ".dat"}:
        try:
            with tempfile.TemporaryDirectory() as folder:
                header, path = read_record(by_type[".hea"], by_type[".dat"], folder)
                leads = header.sig_name
                lead = st.selectbox("Lead (model was trained on MLII)", leads,
                                    index=leads.index("MLII") if "MLII" in leads else 0)
                length = header.sig_len / header.fs
                start = st.number_input("Start (seconds)", 0.0, max(0.0, length - 10), 0.0, 10.0)
                end = min(header.sig_len, int((start + MAX_SECONDS) * header.fs))
                record = wfdb.rdrecord(path, sampfrom=int(start * header.fs), sampto=end,
                                       channels=[leads.index(lead)])
            sig = np.nan_to_num(record.p_signal[:, 0])
            peaks, beats = cut_beats(sig, record.fs)
        except Exception as error:
            st.error(f"Could not read this recording: {error}")
            st.stop()
        if len(beats) == 0:
            st.error("No heartbeats were detected in this section.")
            st.stop()
        if lead != "MLII":
            st.warning("This is not lead MLII, so predictions are even less reliable.")

        model = load_model("ecg_ds1.keras")
        probs = model.predict(beats, verbose=0)
        table = pd.DataFrame({"time (s)": (start + peaks / FS).round(2),
                              "prediction": [NAMES[k] for k in probs.argmax(axis=1)],
                              "score (uncalibrated)": probs.max(axis=1).round(3)})
        st.write(f"{len(table)} beats detected in up to {MAX_SECONDS} seconds")
        st.dataframe(table)

        n = st.number_input("Beat to inspect (row number)", 0, len(table) - 1, 0)
        t = (np.arange(PRE + POST) - PRE) / FS
        cam = grad_cam(model, beats[n])
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, beats[n, :, 0], color="gray")
        dots = ax.scatter(t, beats[n, :, 0], c=cam, cmap="Reds", vmin=0, vmax=1, s=14)
        fig.colorbar(dots, ax=ax, label="Influence")
        ax.set_xlabel("Seconds from detected R peak")
        ax.set_title(f"Predicted: {table['prediction'][n]}")
        show(fig)
    elif files:
        st.info("Please choose exactly two files: one .hea and one .dat.")
