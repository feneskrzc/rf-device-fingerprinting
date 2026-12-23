from wisig import load_dataset


def describe_leaf(x, name):
    print(f"\n--- {name} ---")
    print("type:", type(x))

    if isinstance(x, list):
        print("len:", len(x))
        if len(x) > 0:
            print("first element type:", type(x[0]))
            if hasattr(x[0], "shape"):
                print("first element shape:", x[0].shape)
                print("first element dtype:", x[0].dtype)
            else:
                print("first element preview:", str(x[0])[:300])

    elif hasattr(x, "shape"):
        print("shape:", x.shape)
        print("dtype:", x.dtype)
        print("preview:", x.flatten()[:10])

    else:
        print("preview:", str(x)[:300])


if __name__ == "__main__":
    obj = load_dataset()
    data = obj["data"]

    print("TX sayısı:", len(obj["tx_list"]))
    print("RX sayısı:", len(obj["rx_list"]))
    print("Gün sayısı:", len(obj["capture_date_list"]))
    print("Equalized seçenekleri:", obj["equalized_list"])
    print("Max signal:", obj["max_sig"])

    print("\nÖrnek listeler:")
    print("İlk 10 TX:", obj["tx_list"][:10])
    print("İlk 10 RX:", obj["rx_list"][:10])
    print("Günler:", obj["capture_date_list"])

    for tx_i in range(3):
        for rx_i in range(3):
            for day_i in range(2):
                item = data[tx_i][rx_i][day_i]
                describe_leaf(item, f"data[{tx_i}][{rx_i}][{day_i}]")
