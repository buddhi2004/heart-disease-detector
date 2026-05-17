# # 🫀 Heart Disease Detector

A machine learning project that predicts heart disease risk using a **Neural Network** trained on the Cleveland Heart Disease dataset.

Built as a portfolio project after completing the **Machine Learning Specialization** by Andrew Ng (DeepLearning.AI × Stanford University).

---

## 📌 What it does

- Loads and cleans the UCI Cleveland Heart Disease dataset (303 patients, 13 features)
- Trains a Multi-Layer Perceptron (MLP) neural network
- Achieves ~85% accuracy on unseen test data
- Visualizes results: confusion matrix, age distribution, feature importance
- Predicts heart disease risk for a new custom patient

---

## 🧠 Concepts used

| Concept | Where |
|---|---|
| Data preprocessing | Handling missing values, feature scaling |
| Train/test split | 80/20 split with stratification |
| Neural Network (MLP) | `sklearn.neural_network.MLPClassifier` |
| Model evaluation | Accuracy, Precision, Recall, F1-score |
| Visualization | Confusion matrix, histograms, bar charts |

---

## 🚀 How to run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 2. Run the script
```bash
python heart_disease_detector.py
```

That's it! The dataset downloads automatically. Results are saved as `results.png`.

---

## 📁 Files

```
heart-disease-detector/
├── heart_disease_detector.py   # Main script (fully commented)
├── results.png                 # Output visualizations
└── README.md                   # This file
```

---

## 📊 Dataset

**Cleveland Heart Disease Dataset** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/heart+Disease)

- 303 patient records
- 13 clinical features (age, cholesterol, blood pressure, etc.)
- Binary target: 0 = Healthy, 1 = Heart Disease

---

## 🎓 Certificate

This project was built as part of the **Machine Learning Specialization** portfolio.

- 🏅 [Machine Learning Specialization](https://coursera.org/verify/specialization/KAYXN08HY81I) — DeepLearning.AI × Stanford
- 🏅 [Advanced Learning Algorithms](https://coursera.org/verify/D7BPPUK11LXP) — DeepLearning.AI × Stanford

---

*Built by Illankoon Mudiyanselage Nethmi Buddhiprabha Illankoon*
