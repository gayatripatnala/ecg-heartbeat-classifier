import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import keras

NAMES = ["N (normal group)", "S (supraventricular)", "V (ventricular)",
         "F (fusion)", "Q (unknown)"]

st.title("ECG heartbeat classifier")
st.warning("Student research project. Not a medical device and not for diagnosis.")


@st.cache_resource
def load_model():
    return keras.models.load_model("ecg_cnn_weighted.keras")


source = st.radio("Choose input", ["Pick a sample beat", "Upload a CSV"])

true_label = None
if source == "Pick a sample beat":
    samples = pd.read_csv("samples.csv", header=None)
    i = st.selectbox("Sample number", range(len(samples)))
    row = samples.iloc[i].to_numpy()
    true_label = int(row[187])
else:
    file = st.file_uploader("One beat: a single row of 187 values from 0 to 1", type="csv")
    if file is None:
        st.stop()
    try:
        row = pd.read_csv(file, header=None).iloc[0].to_numpy(dtype=float)
    except ValueError:
        st.error("The file must contain numbers only.")
        st.stop()

beat = row[:187].astype("float32")
if len(beat) != 187 or not np.isfinite(beat).all() or beat.min() < 0 or beat.max() > 1:
    st.error("Expected 187 values between 0 and 1.")
    st.stop()

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(np.arange(187) / 125, beat)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Normalised amplitude")
st.pyplot(fig)
plt.close(fig)

probs = load_model().predict(beat.reshape(1, 187, 1), verbose=0)[0]
best = int(probs.argmax())

st.subheader(f"Prediction: {NAMES[best]}")
st.write(f"Model score: {probs[best]:.1%} (not a calibrated probability)")
if true_label is not None:
    st.write(f"Dataset label: {NAMES[true_label]}")
st.bar_chart(pd.DataFrame({"score": probs}, index=NAMES))
