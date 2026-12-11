# ECG heartbeat classifier

A 1D CNN that classifies ECG heartbeats, tested on patients it has not seen.

**Live demo:** https://ecg-heartbeat-classifier-ah692qc3becna32chkx6wx.streamlit.app/

> Not a diagnostic or clinical decision tool.

![Upload demo](upload_demo.png)

## Main result: unseen patients (DS1 to DS2)
The model used for raw uploads, trained on DS1 and tested on DS2:

| Class | N | S | V | F |
|---|---|---|---|---|
| Recall | 0.954 | 0.103 | 0.818 | 0.067 |
| Precision | 0.951 | 0.130 | 0.771 | 0.059 |

Accuracy 0.907 (always predicting N gives about 0.890), macro recall 0.486,
macro F1 0.481. It misses most S and F beats.

## Mixed patients vs. unseen patients
Same CNN and processing, mean of 3 runs:

| Score | Patients mixed | Unseen patients |
|---|---|---|
| Macro recall | 0.904 | 0.472 |
| S recall | 0.851 | 0.064 |
| V recall | 0.965 | 0.770 |
| F recall | 0.806 | 0.119 |

Mixing patients between training and testing greatly overstates performance.

## Data and method
- [MIT-BIH Arrhythmia Database](https://doi.org/10.13026/C2F305) (Moody and Mark,
  PhysioNet), Open Data Commons Attribution License v1.0, lead MLII.
- AAMI EC57 class groups with the DS1/DS2 patient split of de Chazal et al. (2004).
- Paced records 102, 104, 107 and 217 are excluded. Q beats are also excluded
  because too few remain.
- Records 201 (DS1) and 202 (DS2) are from the same person.
- Uploads are resampled to 360 Hz before beats are cut.
- R-peak detector (WFDB XQRS) on DS2, 150 ms tolerance, whole records:
  sensitivity 99.66%, positive predictivity 99.88%.

## What did not work
- **RR intervals:** no meaningful gain (DS2 S recall 0.056 without, 0.084 with).
- **Temperature scaling:** fitted on 3 DS1 patients, it raised DS2 calibration error
  from 0.038 to 0.326, so it is not applied. This choice was made after seeing DS2.

## Why might S beats fail?
In four Grad-CAM examples the model focused on the start of the QRS complex, with
little on the P wave. S beats are identified largely by timing and P wave, so this
is a possible cause, not a proven one.

![Grad-CAM examples](gradcam.png)

## Earlier experiment: Kaggle data
The "Sample beats" tab uses a 5-class model trained on the
[Kaggle heartbeat dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
(licence not specified), where patients are not separated. Its test macro recall
of 0.895 should not be read as performance on new patients.

![Confusion matrix](confusion_matrix.png)

## Run it (Python 3.13)
```
git clone https://github.com/gayatripatnala/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
pip install -r requirements.txt && streamlit run app.py
```

## Limitations and next steps
Model scores are uncalibrated. The end-to-end pipeline (detector plus classifier)
has not been scored together. Next: study S and F errors patient by patient.
