# RF Device Fingerprinting

[![CI](https://github.com/feneskrzc/rf-device-fingerprinting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/feneskrzc/rf-device-fingerprinting/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A digital forensics research prototype for identifying a wireless transmitter from a prerecorded WiFi preamble. It extracts 18 statistical and spectral features from WiSig ManyTx IQ records, compares three classifiers and provides an interactive Streamlit demo in English and Turkish.

**Scope** — Offline, closed-set identification among ten enrolled transmitters. The application does not capture live RF signals. Each experiment uses a single receiver on a single day. The reported scores cannot establish device identity in a forensic investigation.

## Quick start

Run the commands from the repository root. The reference environment was Windows with 64-bit CPython 3.11.9. The requirements pin the five direct dependencies and Starlette 1.2.0 for Streamlit chart delivery. Other transitive dependencies can vary.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run the following commands.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

[GitHub Actions](.github/workflows/ci.yml) runs these checks on every push and pull request without downloading WiSig. The tests use synthetic IQ records and a temporary model. They cover feature values, invalid inputs, selection rules, duplicates, deterministic splitting, scaling and a train/save/load/predict round trip.

### Obtain WiSig ManyTx

1. Read the [UCLA CORES Lab terms and citation instructions](https://cores.ee.ucla.edu/wisig/license/).
2. Open [WiSig downloads](https://cores.ee.ucla.edu/wisig/downloads/) and choose **ManyTx** under **Compact Subsets & Examples**. The publisher lists a 2.5 GB archive.
3. Extract the archive. Create `data/raw/` in this repository and place `ManyTx.pkl` directly inside it. Keep the original file order. The scripts resolve paths relative to the source tree.
4. Allow memory for the full unpickled dataset and working arrays. Even the inspection scripts load the entire file.

Only load trusted files. Both [pickle and joblib can execute code during loading](https://scikit-learn.org/stable/model_persistence.html). The following SHA-256 identifies the extracted file used in this run (4,182,065,863 bytes). It is a local reproducibility reference, not a publisher signature.

```text
c0319174d40eb64bc49f201743941ebedc5cc0ced284c655cab798b2bdd44275
```

Use `Get-FileHash data/raw/ManyTx.pkl -Algorithm SHA256` in PowerShell or `sha256sum data/raw/ManyTx.pkl` on Linux. Optional structure checks are available with `python src/inspect_pkl.py` and `python src/inspect_wisig_deep.py`.

### Train and compare classifiers

```sh
python src/train_10tx.py
python src/train_10tx_with_plots.py
```

Each command runs the same experiment and prints the selected devices, accuracy, per-class report and confusion matrices. The second also regenerates the five figures in `results/`. Neither writes the demo model.

### Run the interactive demo

```sh
python -m streamlit run src/rf_fingerprint_gui.py
```

English is the default. Select **Türkçe** under **Language / Dil** in the sidebar to switch languages.

1. Click **Train model and build fingerprint database** to train a separate random forest. This creates or replaces `models/rf_fingerprint_model.pkl`. Back up an existing bundle before retraining.
2. Choose **Random held-out sample** for a random held-out example or **Sample from a specific device** to select an enrolled label. Click the corresponding identification button.
3. Inspect the I/Q traces, magnitude, FFT, constellation, predicted and true labels, class scores and feature values. The random choice may repeat records.

The local joblib bundle includes the scaler, classifier, transmitter mapping, selection metadata, threshold and **200 raw WiSig records**. Keep it private. After training, the demo can use this bundle without reopening ManyTx. To evaluate every demo record once, run `python src/evaluate_demo.py`.

### Application screenshots

The following views show one prerecorded example in the running application. Its confidence score describes a single prediction. See [reproduced results](#reproduced-results) for aggregate accuracy.

![Language selector and enrolled transmitters](screenshots/overview.png)

| Signal analysis | Identification and class scores |
| --- | --- |
| [![IQ traces, FFT, magnitude and constellation](screenshots/signals.png)](screenshots/signals.png) | [![Classification of one held-out record](screenshots/result.png)](screenshots/result.png) |

The signal plots visualize WiSig data from UCLA CORES Lab under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [attribution](#attribution-and-licensing).

## Method

The inspected ManyTx file contains 150 transmitter IDs, 18 receiver IDs, four dates and two equalization settings. Coverage varies. See the [WiSig signal description](https://cores.ee.ucla.edu/wisig/overview/).

- [wisig.py](src/wisig.py) reads `data[tx][rx][date][equalization]`. For each experiment, it chooses the combination with the most eligible transmitters. Ties follow dataset order. The first ten eligible IDs become labels 0–9. Selection uses availability counts, never model accuracy.
- Each record contains 256 pairs of I and Q values. Features include I/Q means and standard deviations, magnitude mean, standard deviation, maximum and minimum, RMS, energy, phase mean and variance, I/Q correlation, FFT magnitude mean, standard deviation and maximum, dominant bin and spectral centroid. The original method uses only the first 128 complex FFT bins. Bin indices are unitless.
- [train_10tx.py](src/train_10tx.py) uses the first 40 records per transmitter and a stratified 75/25 random split with seed 42. StandardScaler fits on the 300 training records and transforms the 100 test records. All three classifiers use the same split. [experiment_plots.py](src/experiment_plots.py) renders the figures.
- [rf_fingerprint_gui.py](src/rf_fingerprint_gui.py) requires 50 records per transmitter. It fits StandardScaler and a 200-tree random forest on indices 0–29 per transmitter and reserves indices 30–49 for the demo. Both forests use seed 42.
- Both training paths reject byte-identical IQ records across partitions. Feature extraction operates on individual records. The classifier receives no device IDs, receiver IDs or dates as input features.

## Reproduced results

### Classifier comparison

Receiver **1-1**, **2021-03-15**, equalization **0** (unequalized). Of 145 eligible transmitters, the ten selected IDs in label order were `1-1, 1-10, 1-12, 1-14, 1-15, 1-16, 1-18, 1-19, 1-2, 1-8`.

| Classifier | Correct / tested | Accuracy | Confusion matrix |
| --- | ---: | ---: | --- |
| K-nearest neighbors, k = 5 | 90 / 100 | 90% | [KNN](results/confusion_matrix_knn.png) |
| Support vector machine, RBF kernel | 93 / 100 | 93% | [SVM](results/confusion_matrix_svm.png) |
| Random forest, 200 trees | 99 / 100 | 99% | [Random forest](results/confusion_matrix_random_forest.png) |

![Accuracy on the same 100 held-out records](results/model_accuracy_comparison.png)

Each class contributes ten test records. The forest misclassified one record from label 4 as label 3. The SVM classified only five of ten label 3 records correctly. The [forest feature importance chart](results/random_forest_feature_importance.png) shows impurity-based importance within this fit. Correlated features such as energy and RMS complicate interpretation.

### Streamlit demo

Receiver **18-2**, **2021-03-08**, equalization **0**. The stricter coverage requirement changes the receiver, date and device mapping. Labels 0–9 correspond to `1-1, 1-10, 1-11, 1-12, 1-14, 1-15, 1-16, 1-18, 1-19, 1-2`.

The saved model's highest-scoring label was correct on **185/200 (92.5%)** held-out records. Of those 200 records, 28 fell below the 0.60 threshold. Among the 172 remaining records, 169 predictions were correct. A fresh fit reproduced all 200 class-score vectors. These results describe a separate protocol and cannot be ranked against the table above.

## Interpretation and limitations

- **Shared capture conditions.** No exact IQ duplicates crossed either split in the verified runs. Related packets, channel conditions, receiver characteristics and signal strength can still correlate across partitions. The model may exploit those correlations. A different receiver in a separately trained demo does not test receiver transfer.
- **Small, selected sample.** Each result comes from one split and the first eligible devices and records. A single error changes comparison accuracy by one percentage point. No independent model-selection set, repeated-split uncertainty estimate or external validation is available.
- **Closed set.** All demo records come from enrolled transmitters. The maximum class score is uncalibrated. A low score triggers a warning. The 0.60 cutoff has no validated unknown-device rejection rate.
- **Feature assumptions.** The half-spectrum discards negative-frequency information in complex IQ. Ordinary phase statistics are sensitive to wrapping. Absolute power can reflect propagation and gain.
- **Forensic use.** Treat predictions as exploratory. The software provides no chain of custody, evidence authentication or validated error rates for casework. Further evaluation should hold out entire days, receivers and capture sessions, reserve separate validation data and include unseen transmitters. WiSig compact subsets can overlap, so check record provenance before combining them.

## Attribution and licensing

WiSig is provided by UCLA CORES Lab under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit the creators, link the license, indicate modifications, restrict use of the licensed material to noncommercial purposes and share distributed adaptations under the same or a compatible license. This project selects records and computes features and aggregate evaluation plots. The dataset and model bundle are excluded from Git.

The [publisher requests both citations](https://cores.ee.ucla.edu/wisig/license/).

1. S. Hanna, S. Karunaratne and D. Cabric, “WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting,” *IEEE Access*, 10, 22808–22818, 2022. [DOI](https://doi.org/10.1109/ACCESS.2022.3154790).
2. D. Raychaudhuri et al., “Overview of the ORBIT Radio Grid Testbed for Evaluation of Next-Generation Wireless Network Protocols,” *IEEE WCNC*, 3, 1664–1669, 2005. [Citation and BibTeX](https://cores.ee.ucla.edu/wisig/license/).

The original source code is licensed under the [MIT License](LICENSE), copyright © 2026 Fehmi Enes Kirazci. WiSig data and third-party materials retain their separate terms. See [Third-party materials](THIRD_PARTY.md).
