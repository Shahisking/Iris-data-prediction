# Iris Species Classification (KNN)

An end-to-end machine learning workflow in Google Colab (`Iris_prediction.ipynb`) that classifies iris flowers into three species (`Iris-setosa`, `Iris-versicolor`, and `Iris-virginica`) using **K-Nearest Neighbors (KNN)**.

## Project Overview

- **Dataset:** `Iris.csv` (150 rows, 6 columns: `Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`)
- **Task:** Multi-class Classification
- **Algorithm:** `KNeighborsClassifier` (scikit-learn)
- **Validation Accuracy:** **96.67%** (on a 10% hold-out split, `random_state=42`)

## Workflow Summary

1. **Data Audit & Preprocessing**
   - Loaded `Iris.csv` with `pandas` and inspected summary statistics (`describe()`), data types (`dtypes`), and shape (`(150, 6)`).
   - Verified zero duplicate rows and zero missing/null values.
   - Dropped the non-predictive `Id` column.
   - Encoded the categorical target `Species` into numeric labels (`0`, `1`, `2`) using `.astype('category').cat.codes`.

2. **Exploratory Data Analysis (EDA)**
   - **Box Plot (`PetalLengthCm` by `Species`):**
     - `Iris-setosa`: ~1–2 cm (smallest and clearly separated)
     - `Iris-versicolor`: ~3–5 cm
     - `Iris-virginica`: ~4.5–7 cm (largest)
   - **Scatter Plot (`SepalLengthCm` vs `PetalLengthCm`):** Confirmed `Iris-setosa` is cleanly separable, with minor boundary overlap between `Iris-versicolor` and `Iris-virginica`.
   - **Scatter Plot (`SepalWidthCm` vs `PetalWidthCm`):** Visualized width-based separation across species.

3. **Model Training & Evaluation**
   - Split features (`X`) and target (`y`) using `train_test_split` with `test_size=0.10` and `random_state=42`.
   - Trained a baseline `KNeighborsClassifier` model.
   - Evaluated using `accuracy_score`, `classification_report`, and `confusion_matrix`.

   | Metric | Value |
   | :--- | :---: |
   | **Accuracy** | `0.9667` (96.67%) |
   | **Classes** | `0`: Iris-setosa, `1`: Iris-versicolor, `2`: Iris-virginica |

4. **Unseen Sample Inference**
   - Tested a new sample (`[5.0, 3.5, 1.4, 0.2]`) passed as a `pandas.DataFrame` with matching feature names:
     - **Output:** `Prediction : Iris-setosa`

## Tech Stack

- Python
- NumPy & Pandas
- Matplotlib & Seaborn
- Scikit-learn (`train_test_split`, `KNeighborsClassifier`, `accuracy_score`, `classification_report`, `confusion_matrix`)
- Google Colab

## How to Run

1. Open `Iris_prediction.ipynb` in Google Colab or Jupyter Notebook.
2. Upload `Iris.csv` to the working directory (or update the file path in `pd.read_csv()`).
3. Run all cells sequentially to reproduce the plots, metrics, and unseen sample prediction.

## Example Inference Code

```python
import pandas as pd

feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

new_samples = pd.DataFrame(
    [[5.0, 3.5, 1.4, 0.2]],
    columns=feature_cols,
)

preds = model.predict(new_samples)
pred = int(preds[0])

label_map = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica",
}

print(f"Prediction : {label_map.get(pred, f'Unexpected class label: {pred}')}")
```

## Planned Improvements

- Wrap `StandardScaler` and `KNeighborsClassifier` inside a scikit-learn `Pipeline` to prevent data leakage and ensure consistent distance scaling.
- Use `stratify=y` in `train_test_split` and tune `n_neighbors` (`k`) using cross-validation.
- Test borderline samples (`predict_proba`) between `Iris-versicolor` and `Iris-virginica`.