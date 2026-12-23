import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from wisig import (N_TX, SEED, check_disjoint, extract_rf_features,
                   find_best_combination, load_dataset)

N_PER_TX = 40


def build_dataset(obj, best):
    data = obj["data"]
    tx_list = obj["tx_list"]

    selected_tx = best["valid_tx"][:N_TX]

    X_raw = []
    y = []
    selected_tx_names = []

    for label, tx_i in enumerate(selected_tx):
        tx_name = tx_list[tx_i]
        selected_tx_names.append(tx_name)

        arr = data[tx_i][best["rx_i"]][best["day_i"]][best["eq_i"]]
        arr = arr[:N_PER_TX]

        for sample in arr:
            X_raw.append(sample)
            y.append(label)

    return np.array(X_raw), np.array(y), selected_tx_names


def split_dataset(samples, labels):
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.25, random_state=SEED, stratify=labels
    )
    check_disjoint(samples[train], samples[test])
    features = np.array([extract_rf_features(sample) for sample in samples])
    scaler = StandardScaler()
    return (scaler.fit_transform(features[train]), scaler.transform(features[test]),
            labels[train], labels[test])


def main(plots=False):
    if plots:
        import experiment_plots
        experiment_plots.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset yükleniyor...")
    obj = load_dataset()
    best = find_best_combination(obj, N_PER_TX)

    print("\nSeçilen deney kombinasyonu:")
    print("Receiver index:", best["rx_i"])
    print("Receiver name :", best["rx_name"])
    print("Day index     :", best["day_i"])
    print("Day name      :", best["day_name"])
    print("Equalized idx :", best["eq_i"])
    print("Equalized val :", best["eq_value"])
    print("Uygun TX sayısı:", len(best["valid_tx"]))

    X_raw, y, selected_tx_names = build_dataset(obj, best)

    print("\nSeçilen transmitter cihazları:")
    for idx, name in enumerate(selected_tx_names):
        print(f"Label {idx}: TX {name}")

    print("\nX_raw shape:", X_raw.shape)
    print("y shape:", y.shape)

    del obj
    X_train_scaled, X_test_scaled, y_train, y_test = split_dataset(X_raw, y)
    print("X_features shape:", (len(y), X_train_scaled.shape[1]))

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED)
    }

    accuracies = []
    model_names = []

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)

        accuracies.append(acc)
        model_names.append(name)

        print("\n" + "=" * 50)
        print(name)
        print("Accuracy:", acc)
        print("\nClassification Report:")
        print(classification_report(y_test, preds, zero_division=0))
        print("Confusion Matrix:")
        print(cm)

        if plots:
            experiment_plots.plot_confusion_matrix(cm, list(range(N_TX)), name)
            if name == "Random Forest":
                experiment_plots.plot_feature_importance(model)

    if plots:
        experiment_plots.plot_model_accuracy(model_names, accuracies)
        print("Grafikler kaydedildi:", experiment_plots.RESULTS_DIR)


if __name__ == "__main__":
    main()
