from prepare_data import load_dataset, split_dataset
from sklearn.model_selection import train_test_split
import numpy as np
from mlp import MLP
from sklearn.preprocessing import StandardScaler

def main():
    # Load
    df = load_dataset("data/data.csv")

    # split train/test
    train_df, test_df = split_dataset(df, test_size=0.2, random_state=42)

    train_df["target"] = train_df["diagnosis"].map({"M": 1, "B": 0})
    test_df["target"] = test_df["diagnosis"].map({"M": 1, "B": 0})

    # drop non-numeric columns (e.g., `diagnosis`) from features
    X_train = train_df.drop(columns=["target", "diagnosis"])
    y_train = train_df["target"].values.astype(int)

    X_test = test_df.drop(columns=["target", "diagnosis"])
    y_test = test_df["target"].values.astype(int)

    # standard scaling
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test  = scaler.transform(X_test)

    print(X_train.shape)
    print(X_test.shape)

    # build model
    input_size = X_train.shape[1]
    
    model = MLP(input_size=input_size, output_size=2, hidden_count=2, hidden_units=32)

    # train
    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=32,
        lr=0.001,
        X_val=X_test,
        y_val=y_test,
        early_stopping=True,
        patience=5,
        verbose=1,
    )

    # evaluate on test
    preds = model.predict(X_test)
    test_acc = np.mean(preds == y_test)
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
