# src/data_loader.py
import pandas as pd
import os

def load_nsl_kdd(path_train, path_test, header=None):
    # NSL-KDD common format: 42 columns (41 features + label)
    # If header is None, we read without header and set default names.
    if header is None:
        # create generic column names
        cols = [f"f{i}" for i in range(1, 42)]  # 41 features
        cols.append("label")
    else:
        cols = header
    train = pd.read_csv(path_train, header=None, names=cols)
    test = pd.read_csv(path_test, header=None, names=cols)
    return train, test

def sample_check(df, name="df", n=5):
    print(f"=== Sample from {name} ===")
    print(df.head(n))
    print(df.label.value_counts().head(20))

if __name__ == "__main__":
    # quick local test - change paths if needed
    base = os.path.join("data","NSL-KDD")
    train_p = os.path.join(base,"KDDTrain+.txt")
    test_p = os.path.join(base,"KDDTest+.txt")
    if os.path.exists(train_p):
        tr, te = load_nsl_kdd(train_p, test_p)
        sample_check(tr, "train")
        sample_check(te, "test")
    else:
        print("NSL-KDD files not found under data/NSL-KDD/")
