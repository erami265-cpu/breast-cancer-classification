# Breast Cancer Diagnosis from Cell Nucleus Measurements

**Enrique Elias Ramirez** · University of California, Riverside · ECE 16: Data Science for Engineering Applications (Fall 2026)

This project uses machine learning to classify breast tumors as **malignant** or **benign** from 30 measurements of cell nuclei taken from fine needle aspiration (FNA) biopsy images. Because a missed cancer is the costliest error, models are judged mainly on **recall (sensitivity)** for the malignant class.

## Results

| Model | Accuracy | Recall | Missed cancers (of 42) |
| --- | --- | --- | --- |
| K-nearest neighbors (k = 3) | 96.5% | 0.929 | 3 |
| Support vector machine (RBF, C = 3) | **99.1%** | **0.976** | **1** |
| 1-D convolutional neural network | **99.1%** | **0.976** | **1** |

The SVM is the recommended model: it matches the CNN's accuracy, trains in milliseconds, and gives the same result on every run. Reducing the 23 selected features to 7 principal components with PCA lowered accuracy for all three models.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository (CC BY 4.0).

- 569 tumors: 357 benign (63%) and 212 malignant (37%)
- 30 numeric features: 10 nucleus traits (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each as mean, standard error, and worst value
- No missing values

`breast_cancer_wisconsin_diagnostic.csv` contains the full dataset. In the `target` column, 0 = malignant and 1 = benign; the `diagnosis` column spells it out.

## Method

1. **Preprocessing:** standardized every feature (mean 0, std 1), with the scaler fit on training data only.
2. **Feature selection:** kept the 23 features with |r| ≥ 0.3 correlation to the diagnosis.
3. **Split:** 80/20 stratified train/test split (455 training, 114 test samples).
4. **Models and tuning:** KNN (k, distance metric) and SVM (C, kernel) tuned with 5-fold cross-validation; CNN (filters, learning rate, activation, epochs) tuned on a 20% validation split, with early stopping.
5. **Dimensionality reduction:** PCA keeping 95% of the variance, then all three models re-tuned and re-evaluated.

## Files

| File | Contents |
| --- | --- |
| `EE16_Phase2_3_BreastCancer_Colab.ipynb` | Data loading, statistics, missing values, scaling, correlation, feature selection, visualizations |
| `EE16_Final_BreastCancer_Colab.ipynb` | KNN, SVM and CNN training, hyperparameter tuning, PCA, evaluation |
| `breast_cancer_wisconsin_diagnostic.csv` | The dataset |

## How to run

Open either notebook in [Google Colab](https://colab.research.google.com) and click **Runtime → Run all**. Every library used (pandas, NumPy, scikit-learn, TensorFlow, Matplotlib, seaborn, SciPy) is preinstalled in Colab, and the notebooks load the dataset directly from scikit-learn. The final notebook takes about 5 minutes.

## References

1. W. N. Street, W. H. Wolberg, and O. L. Mangasarian. Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE Symposium on Electronic Imaging*, vol. 1905, pp. 861–870, 1993.
2. A. F. M. Agarap. [On breast cancer detection: An application of machine learning algorithms on the Wisconsin diagnostic dataset](https://arxiv.org/abs/1711.07831). *ICMLSC*, pp. 5–9, 2018.
