# Titanic Train-Test Split Project 🚢

## Overview

This project demonstrates how to perform a **train-test split** using the classic Titanic dataset. The goal is to prepare the data for machine learning by dividing it into training and testing subsets, which helps evaluate model performance on unseen data.

The Titanic dataset is widely used for binary classification tasks, where the objective is to predict whether a passenger survived or not.

---

## Dataset

The dataset typically contains the following features:

* PassengerId
* Pclass (Ticket class)
* Name
* Sex
* Age
* SibSp (Number of siblings/spouses aboard)
* Parch (Number of parents/children aboard)
* Ticket
* Fare
* Cabin
* Embarked (Port of embarkation)
* Survived (Target variable)

---

## Objective

* Load and explore the dataset
* Perform data preprocessing (handling missing values, encoding, etc.)
* Split the dataset into **training** and **testing** sets
* Prepare data for machine learning models

---

## Train-Test Split

We use `train_test_split` from `sklearn.model_selection` to divide the dataset.

### Why Split Data?

* **Training set**: Used to train the model
* **Testing set**: Used to evaluate model performance

### Typical Split Ratio

* 80% Training
* 20% Testing

---

## Implementation

```python
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("titanic.csv")

# Features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)
```

---

## Key Parameters

* `test_size`: Proportion of dataset used for testing
* `random_state`: Ensures reproducibility
* `shuffle`: Whether to shuffle data before splitting

---

## Project Structure

```
titanic-train-test-split/
│
├── data/
│   └── titanic.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   └── split.py
│
├── README.md
└── requirements.txt
```

---

## Requirements

Install dependencies using:

```bash
pip install pandas scikit-learn
```

---

## Future Improvements

* Add feature engineering
* Apply multiple ML models
* Perform cross-validation
* Hyperparameter tuning

---

## License

This project is open-source and available under the MIT License.

---

## Acknowledgements

* Kaggle Titanic Dataset
* Scikit-learn documentation

---

✨ Feel free to fork this repo and experiment with different models!
