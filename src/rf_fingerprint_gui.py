import random
import joblib
import numpy as np
import streamlit as st
import matplotlib

matplotlib.use("Agg")  # Render to files or Streamlit without a desktop event loop.
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from wisig import (FEATURE_NAMES, MODEL_PATH, N_TX, SEED, check_disjoint,
                   extract_rf_features, find_best_combination, load_dataset)

N_TRAIN_PER_TX = 30
N_DEMO_PER_TX = 20
CONFIDENCE_THRESHOLD = 0.60


def build_training_and_demo_data(obj, best):
    data = obj["data"]
    tx_list = obj["tx_list"]

    selected_tx_indices = best["valid_tx"][:N_TX]

    X_train_raw = []
    y_train = []
    demo_pool = []
    selected_tx_names = []

    for label, tx_i in enumerate(selected_tx_indices):
        tx_name = tx_list[tx_i]
        selected_tx_names.append(tx_name)

        arr = data[tx_i][best["rx_i"]][best["day_i"]][best["eq_i"]]

        train_samples = arr[:N_TRAIN_PER_TX]
        demo_samples = arr[N_TRAIN_PER_TX:N_TRAIN_PER_TX + N_DEMO_PER_TX]

        for sample in train_samples:
            X_train_raw.append(sample)
            y_train.append(label)

        for sample in demo_samples:
            demo_pool.append({
                "true_label": label,
                "true_tx_name": tx_name,
                "sample": sample.copy()
            })

    return np.array(X_train_raw), np.array(y_train), demo_pool, selected_tx_names


def train_and_save_model():
    obj = load_dataset()
    best = find_best_combination(obj, N_TRAIN_PER_TX + N_DEMO_PER_TX)

    X_train_raw, y_train, demo_pool, selected_tx_names = build_training_and_demo_data(obj, best)

    check_disjoint(X_train_raw, (item["sample"] for item in demo_pool))
    X_train_features = np.array([extract_rf_features(sample) for sample in X_train_raw])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=SEED
        ))
    ])

    pipeline.fit(X_train_features, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    saved_data = {
        "pipeline": pipeline,
        "selected_tx_names": selected_tx_names,
        "best": best,
        "demo_pool": demo_pool,
        "feature_names": FEATURE_NAMES,
        "confidence_threshold": CONFIDENCE_THRESHOLD
    }

    joblib.dump(saved_data, MODEL_PATH)

    return saved_data


def load_trained_system():
    if not MODEL_PATH.is_file():
        return None
    return joblib.load(MODEL_PATH)


def identify_signal(sample, system_data, english=False):
    pipeline = system_data["pipeline"]
    selected_tx_names = system_data["selected_tx_names"]
    threshold = system_data["confidence_threshold"]

    features = extract_rf_features(sample).reshape(1, -1)

    predicted_label = pipeline.predict(features)[0]
    probabilities = pipeline.predict_proba(features)[0]

    confidence = float(np.max(probabilities))
    predicted_tx_name = selected_tx_names[predicted_label]

    if confidence < threshold:
        status = "Low confidence" if english else "Bilinmeyen / Güven düşük"
    else:
        status = "Identified" if english else "Tanındı"

    return {
        "features": features.flatten(),
        "predicted_label": predicted_label,
        "predicted_tx_name": predicted_tx_name,
        "confidence": confidence,
        "status": status,
        "probabilities": probabilities
    }


def plot_iq_signal(sample, english=False):
    i = sample[:, 0]
    q = sample[:, 1]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(i, label="I")
    ax.plot(q, label="Q")
    ax.set_title("I/Q samples in the time domain" if english else "RF/IQ Örneği - Zaman Alanı")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True)
    return fig


def plot_magnitude(sample, english=False):
    i = sample[:, 0]
    q = sample[:, 1]
    magnitude = np.sqrt(i ** 2 + q ** 2)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(magnitude)
    ax.set_title("Signal magnitude" if english else "Sinyal Genliği")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Magnitude")
    ax.grid(True)
    return fig


def plot_fft(sample, english=False):
    i = sample[:, 0]
    q = sample[:, 1]
    complex_iq = i + 1j * q

    fft_vals = np.abs(np.fft.fft(complex_iq))
    fft_half = fft_vals[:len(fft_vals) // 2]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(fft_half)
    ax.set_title("FFT spectrum" if english else "FFT Spektrumu")
    ax.set_xlabel("Frequency bin")
    ax.set_ylabel("Magnitude")
    ax.grid(True)
    return fig


def plot_constellation(sample, english=False):
    i = sample[:, 0]
    q = sample[:, 1]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(i, q, s=10)
    ax.set_title("I-Q constellation" if english else "I-Q Constellation")
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    ax.grid(True)
    return fig


def show_plot(fig):
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)


def main():
    st.set_page_config(
        page_title="RF Fingerprint Device Identifier",
        layout="wide"
    )

    language = st.sidebar.selectbox("Language / Dil", ["English", "Türkçe"])
    english = language == "English"

    def t(en, tr):
        return en if english else tr

    st.title(t("RF Device Fingerprinting", "RF Parmak İzi ile Cihaz Tanıma Uygulaması"))
    st.write(t(
        "Identify a wireless transmitter from prerecorded WiSig IQ samples. "
        "This application does not capture live RF signals.",
        "Bu uygulama önceden kaydedilmiş WiSig IQ örnekleriyle kablosuz cihazları tanır. "
        "Canlı RF sinyali yakalamaz."
    ))
    st.caption(t(
        "All samples come from enrolled devices. Scores below 60% indicate low confidence. "
        "Unknown-device detection has not been validated.",
        "Tüm örnekler kayıtlı cihazlara aittir. %60 altındaki skor düşük güveni belirtir. "
        "Bilinmeyen cihaz tespiti doğrulanmamıştır."
    ))

    st.sidebar.title(t("Menu", "Menü"))

    if st.sidebar.button(t("Train model and build fingerprint database", "Modeli Eğit ve Fingerprint Veritabanı Oluştur")):
        with st.spinner(t("Loading the dataset and training the model…", "Dataset yükleniyor ve model eğitiliyor... Bu işlem biraz sürebilir.")):
            try:
                system_data = train_and_save_model()
            except (FileNotFoundError, ValueError) as error:
                st.error(str(error))
                return

        st.success(t("Model trained and fingerprint database created.", "Model eğitildi ve fingerprint veritabanı oluşturuldu."))

        best = system_data["best"]

        st.subheader(t("Selected capture conditions", "Seçilen RF Kayıt Koşulu"))
        st.write(f"Receiver: `{best['rx_name']}`")
        st.write(t("Capture date", "Kayıt günü") + f": `{best['day_name']}`")
        st.write(f"Equalized: `{best['eq_value']}`")

        st.subheader(t("Enrolled devices", "Kayıtlı Cihazlar"))
        for label, tx_name in enumerate(system_data["selected_tx_names"]):
            st.write(f"Label {label}: TX {tx_name}")

    system_data = load_trained_system()

    if system_data is None:
        st.warning(t("No saved model found. Train one from the sidebar.", "Henüz kayıtlı model yok. Önce sol menüden modeli eğit."))
        return

    st.sidebar.markdown("---")
    st.sidebar.subheader(t("Device identification", "Cihaz Tanıma"))

    random_option = t("Random held-out sample", "Rastgele bilinmeyen RF örneği")
    option = st.sidebar.radio(
        t("Sample selection", "RF örneği seçme yöntemi"),
        [random_option, t("Sample from a specific device", "Belirli cihazdan test örneği")]
    )

    selected_item = None

    if option == random_option:
        if st.sidebar.button(t("Identify random sample", "RF Örneği Seç ve Tanı")):
            selected_item = random.choice(system_data["demo_pool"])

    else:
        device_labels = list(range(len(system_data["selected_tx_names"])))
        selected_label = st.sidebar.selectbox(t("Device label", "Cihaz label seç"), device_labels)

        if st.sidebar.button(t("Identify sample from this device", "Bu Cihazdan RF Örneği Seç ve Tanı")):
            candidates = [
                item for item in system_data["demo_pool"]
                if item["true_label"] == selected_label
            ]
            selected_item = random.choice(candidates)

    st.subheader(t("Devices in the fingerprint database", "Fingerprint Veritabanındaki Kayıtlı Cihazlar"))

    cols = st.columns(5)
    for idx, tx_name in enumerate(system_data["selected_tx_names"]):
        with cols[idx % 5]:
            st.info(f"Label {idx}\n\nTX {tx_name}")

    if selected_item is not None:
        sample = selected_item["sample"]
        result = identify_signal(sample, system_data, english)

        st.markdown("---")
        st.subheader(t("Selected RF/IQ sample", "Seçilen RF/IQ Sinyal Örneği"))

        col1, col2 = st.columns(2)

        with col1:
            show_plot(plot_iq_signal(sample, english))
            show_plot(plot_magnitude(sample, english))

        with col2:
            show_plot(plot_fft(sample, english))
            show_plot(plot_constellation(sample, english))

        st.markdown("---")
        st.subheader(t("Identification result", "Cihaz Tanıma Sonucu"))

        col_a, col_b, col_c, col_d = st.columns(4)

        with col_a:
            st.metric(t("True device", "Gerçek Cihaz"), f"Label {selected_item['true_label']}")

        with col_b:
            st.metric(t("Predicted device", "Tahmin Edilen Cihaz"), f"Label {result['predicted_label']}")

        with col_c:
            st.metric(t("Confidence", "Güven Skoru"), f"{result['confidence']:.2%}" if english else f"%{result['confidence'] * 100:.2f}")

        with col_d:
            st.metric(t("Status", "Durum"), result["status"])

        st.write(t("True TX", "Gerçek TX") + f": `{selected_item['true_tx_name']}`")
        st.write(t("Predicted TX", "Tahmin Edilen TX") + f": `{result['predicted_tx_name']}`")

        if selected_item["true_label"] == result["predicted_label"]:
            st.success(t("Correct identification", "Sonuç: Doğru tanıma"))
        else:
            st.error(t("Incorrect identification", "Sonuç: Yanlış tanıma"))

        st.subheader(t("Class probabilities", "Sınıf Olasılıkları"))

        prob_dict = {
            f"Label {i}": float(prob)
            for i, prob in enumerate(result["probabilities"])
        }

        st.bar_chart(prob_dict)

        st.subheader(t("Extracted RF fingerprint features", "Çıkarılan RF Fingerprint Özellikleri"))

        feature_dict = {
            name: float(value)
            for name, value in zip(system_data["feature_names"], result["features"])
        }

        st.dataframe(feature_dict, width="stretch")


if __name__ == "__main__":
    main()
