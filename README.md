# Census Income Classification with PyTorch

## Overview
This project trains a PyTorch tabular neural network to predict whether an individual earns more than $50,000 annually.

## Project structure
```text
census-income-workshop/
├── income.csv
├── notebooks/
│   └── census_income_workshop.ipynb
├── requirements.txt
└── README.md
```

## Dataset
The supplied `income.csv` contains 30,000 records and 10 columns. The `label` column (0 = income <= $50K, 1 = income > $50K) is used as the target. The duplicate text `income` column is excluded from model inputs to avoid target leakage.

## Setup
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start Jupyter:
   ```bash
   jupyter notebook
   ```
4. Open `notebooks/census_income_workshop.ipynb` and run all cells.

## Model configuration
- Training rows: first 25,000
- Testing rows: next 5,000
- Categorical features: sex, education, marital-status, workclass, occupation
- Continuous features: age, education-num, hours-per-week
- Hidden layer: 50 neurons
- Dropout: 0.4
- Loss: `CrossEntropyLoss`
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 300
- Random seed: 42

## Actual test results
- Test loss: **0.2593**
- Test accuracy: **88.34%**

Confusion matrix:
```text
[[3206  371]
 [ 212 1211]]
```

## Submission
Commit `income.csv`, `notebooks/census_income_workshop.ipynb`, `requirements.txt`, and `README.md` to your GitHub repository. Submit the repository URL in the Moodle LMS workshop submission box.
