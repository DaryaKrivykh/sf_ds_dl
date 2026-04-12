import pandas as pd
import joblib
import tensorflow as tf

INPUT_PATH = "test.csv"

def main():
    data = pd.read_csv(INPUT_PATH)
    data.columns = data.columns.str.strip()

    ids = data["ID"]
    X = data.drop(columns=["ID"])

    preprocessor = joblib.load("preprocessor.pkl")

    X_processed = preprocessor.transform(X)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    model = tf.keras.models.load_model("best_nn_model.keras")

    probs = model.predict(X_processed).ravel()
    preds = (probs >= 0.5).astype(int)

    result = pd.DataFrame({
        "ID": ids,
        "class": preds
    })

    result.to_csv("inference_results.csv", index=False)

    print("Saved predictions to inference_results.csv")

if __name__ == "__main__":
    main()