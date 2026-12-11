# ECG heartbeat classifier

A 1D CNN that sorts single ECG heartbeats into 5 classes.

![App screenshot](app_screenshot.png)

**Live demo:** https://ecg-heartbeat-classifier-ah692qc3becna32chkx6wx.streamlit.app/

> Not a diagnostic or clinical decision tool.

## Problem
Abnormal heartbeats are rare among normal ones, so a model can look accurate
while missing them. This project measures recall for each class.

## Data
[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat),
derived from the PhysioNet MIT-BIH Arrhythmia Database. Download it from Kaggle.
Kaggle licence: Not specified
Original data: Moody, G. and Mark, R. MIT-BIH Arrhythmia Database, PhysioNet,
https://doi.org/10.13026/C2F305, under the Open Data Commons Attribution License v1.0.

## Run it (Python 3.13)
```
git clone https://github.com/gayatripatnala/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
pip install -r requirements.txt && streamlit run app.py
```

## Results
Validation comparison:

| Model | Accuracy | Macro recall | S recall | F recall |
|---|---|---|---|---|
| Random forest | 0.975 | 0.811 | 0.618 | 0.594 |
| CNN | 0.984 | 0.876 | 0.737 | 0.703 |
| CNN with class weights | 0.980 | 0.912 | 0.845 | 0.789 |

Final model on the test set: accuracy 0.976, macro recall 0.895.

| Class | N | S | V | F | Q |
|---|---|---|---|---|---|
| Recall | 0.985 | 0.808 | 0.940 | 0.753 | 0.988 |
| Precision | 0.989 | 0.702 | 0.946 | 0.824 | 0.981 |

![Confusion matrix](confusion_matrix.png)

## Upload a raw recording
The app reads a WFDB `.hea` and `.dat` pair, detects R peaks, classifies each beat
and shows a Grad-CAM highlight. This uses a separate model trained on MIT-BIH DS1.
Beat detection accuracy has not been measured.

![Upload demo](upload_demo.png)

## What the model looks at
In four example beats, the highlight sat mainly at the start of the QRS complex,
with little on the P wave. Four examples are only a hint.

![Grad-CAM examples](gradcam.png)

## Limitations
- Data is not split by patient, so scores on new patients are likely lower.
- 18% of S and 17% of F test beats were predicted as N.
- Q means unclassifiable, and N includes some beats that are not strictly normal.
- Model scores are not calibrated probabilities.

## Next steps
Find out why S and F beats fail on new patients, starting with per-patient errors.
