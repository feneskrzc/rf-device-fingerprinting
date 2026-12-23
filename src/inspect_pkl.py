from wisig import DATASET_PATH, load_dataset


def describe(obj, name="root", depth=0, max_depth=3):
    indent = "  " * depth

    if hasattr(obj, "shape"):
        print(
            f"{indent}{name}: type={type(obj)}, "
            f"shape={obj.shape}, dtype={getattr(obj, 'dtype', None)}"
        )
        return

    if isinstance(obj, dict):
        print(f"{indent}{name}: dict, keys={list(obj.keys())[:30]}")
        if depth < max_depth:
            for k, v in list(obj.items())[:30]:
                describe(v, name=str(k), depth=depth + 1, max_depth=max_depth)
        return

    if isinstance(obj, (list, tuple)):
        print(f"{indent}{name}: {type(obj).__name__}, len={len(obj)}")
        if len(obj) > 0 and depth < max_depth:
            describe(obj[0], name=f"{name}[0]", depth=depth + 1, max_depth=max_depth)
        return

    print(f"{indent}{name}: type={type(obj)}, preview={str(obj)[:150]}")


if __name__ == "__main__":
    obj = load_dataset()
    print("Dosya:", DATASET_PATH)
    print("Boyut:", round(DATASET_PATH.stat().st_size / (1024 ** 3), 2), "GiB")
    describe(obj)
