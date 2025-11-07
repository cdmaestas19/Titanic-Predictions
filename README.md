# Titanic Survival Prediction Project

This project predicts which passengers survived the Titanic disaster using machine learning.

## Project Structure

```
KaggleTitanic/
├── data/
│   ├── train.csv          # Training data with survival labels
│   ├── test.csv           # Test data (no survival labels)
│   ├── gender_submission.csv  # Sample submission file
│   └── submission.csv     # Generated predictions (created after running script)
├── titanic/
│   └── Titanic.py         # Main prediction script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Script

From the project root directory:
```bash
python titanic/Titanic.py
```

Or from the titanic directory:
```bash
cd titanic
python Titanic.py
```

## What the Script Does

1. **Data Loading**: Loads training and test datasets
2. **Data Exploration**: Shows basic statistics and missing values
3. **Feature Engineering**: 
   - Extracts titles from names (Mr, Mrs, Miss, Master, etc.)
   - Creates family size feature
   - Identifies passengers traveling alone
   - Creates age and fare groups
   - Handles missing values intelligently
4. **Model Training**: Trains multiple models:
   - Random Forest
   - Gradient Boosting
   - Logistic Regression
5. **Model Selection**: Chooses the best model based on validation accuracy
6. **Predictions**: Generates predictions for the test set
7. **Analysis**: Analyzes which types of people were more likely to survive

## Key Insights

The script will analyze survival rates by:
- Gender (women had higher survival rates)
- Class (first class passengers had higher survival rates)
- Title (Mrs, Miss, Master had higher survival rates)
- Age (children had higher survival rates)
- Family size
- Embarkation port
- Cabin status

## Output

The script generates:
- `data/submission.csv`: Predictions for the test set in Kaggle submission format
- Console output with model performance and survival analysis

## Next Steps

- Experiment with different features
- Try more advanced models (XGBoost, Neural Networks)
- Perform more sophisticated feature engineering
- Tune hyperparameters
- Use ensemble methods

