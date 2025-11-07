"""
Titanic Survival Prediction Project
Predicts which passengers survived the Titanic disaster based on passenger data.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

# Get the project root directory (parent of titanic folder)
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'

# Load the data
print("Loading data...")
train_df = pd.read_csv(data_dir / 'train.csv')
test_df = pd.read_csv(data_dir / 'test.csv')

print(f"Training set shape: {train_df.shape}")
print(f"Test set shape: {test_df.shape}")
print("\nFirst few rows of training data:")
print(train_df.head())
print("\nTraining data info:")
print(train_df.info())
print("\nMissing values in training data:")
print(train_df.isnull().sum())
print("\nSurvival rate:")
print(train_df['Survived'].value_counts(normalize=True))

# Feature Engineering Functions
def extract_title(name):
    """Extract title from passenger name"""
    title = name.split(',')[1].split('.')[0].strip()
    # Group rare titles
    rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 
                   'Rev', 'Sir', 'Jonkheer', 'Dona']
    if title in rare_titles:
        return 'Rare'
    elif title == 'Mlle':
        return 'Miss'
    elif title == 'Ms':
        return 'Miss'
    elif title == 'Mme':
        return 'Mrs'
    else:
        return title

def create_features(df):
    """Create new features from existing data"""
    df = df.copy()
    
    # Extract title from name
    df['Title'] = df['Name'].apply(extract_title)
    
    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Is alone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Age groups
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                           labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
    
    # Fare groups
    df['FareGroup'] = pd.qcut(df['Fare'], q=4, labels=['Low', 'Medium', 'High', 'VeryHigh'], duplicates='drop')
    
    # Fill missing ages based on title and class
    df['Age'].fillna(df.groupby(['Title', 'Pclass'])['Age'].transform('median'), inplace=True)
    
    # Fill missing embarked with most common
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    
    # Fill missing fare with median based on class
    df['Fare'].fillna(df.groupby('Pclass')['Fare'].transform('median'), inplace=True)
    
    # Cabin information (has cabin or not)
    df['HasCabin'] = df['Cabin'].notna().astype(int)
    
    # Extract deck from cabin
    df['Deck'] = df['Cabin'].str[0].fillna('Unknown')
    
    return df

# Prepare the data
print("\n" + "="*50)
print("Feature Engineering...")
print("="*50)

train_processed = create_features(train_df)
test_processed = create_features(test_df)

# Select features for modeling
feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                   'Embarked', 'Title', 'FamilySize', 'IsAlone', 'HasCabin']

# Convert categorical variables to numeric
def encode_features(df):
    """Encode categorical features"""
    df = df.copy()
    
    # Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # Embarked
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    
    # Title
    title_mapping = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4}
    df['Title'] = df['Title'].map(title_mapping).fillna(4)
    
    return df

train_encoded = encode_features(train_processed)
test_encoded = encode_features(test_processed)

# Prepare X and y
X = train_encoded[feature_columns]
y = train_encoded['Survived']
X_test = test_encoded[feature_columns]

# Split training data for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Train multiple models
print("\n" + "="*50)
print("Training Models...")
print("="*50)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        train_pred = model.predict(X_train_scaled)
        val_pred = model.predict(X_val_scaled)
    else:
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
    
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    
    results[name] = {
        'model': model,
        'train_acc': train_acc,
        'val_acc': val_acc
    }
    
    print(f"  Training Accuracy: {train_acc:.4f}")
    print(f"  Validation Accuracy: {val_acc:.4f}")

# Find best model
best_model_name = max(results, key=lambda x: results[x]['val_acc'])
best_model = results[best_model_name]['model']

print(f"\n{'='*50}")
print(f"Best Model: {best_model_name}")
print(f"Validation Accuracy: {results[best_model_name]['val_acc']:.4f}")
print(f"{'='*50}")

# Feature importance (for tree-based models)
if hasattr(best_model, 'feature_importances_'):
    print("\nFeature Importances:")
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance)

# Make predictions on test set
print("\n" + "="*50)
print("Making Predictions on Test Set...")
print("="*50)

if best_model_name == 'Logistic Regression':
    predictions = best_model.predict(X_test_scaled)
else:
    predictions = best_model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': predictions
})

submission.to_csv(data_dir / 'submission.csv', index=False)
print(f"\nSubmission file saved to '{data_dir / 'submission.csv'}'")
print(f"Predictions: {submission['Survived'].value_counts().to_dict()}")

# Analysis: What sorts of people were more likely to survive?
print("\n" + "="*50)
print("Survival Analysis: What sorts of people were more likely to survive?")
print("="*50)

analysis_df = train_processed.copy()
analysis_df['Survived'] = train_df['Survived']

print("\n1. Survival by Gender:")
print(analysis_df.groupby('Sex')['Survived'].agg(['mean', 'count']))

print("\n2. Survival by Class:")
print(analysis_df.groupby('Pclass')['Survived'].agg(['mean', 'count']))

print("\n3. Survival by Title:")
print(analysis_df.groupby('Title')['Survived'].agg(['mean', 'count']).sort_values('mean', ascending=False))

print("\n4. Survival by Age Group:")
print(analysis_df.groupby('AgeGroup')['Survived'].agg(['mean', 'count']))

print("\n5. Survival by Family Size:")
print(analysis_df.groupby('FamilySize')['Survived'].agg(['mean', 'count']))

print("\n6. Survival by Embarkation Port:")
print(analysis_df.groupby('Embarked')['Survived'].agg(['mean', 'count']))

print("\n7. Survival by Cabin Status:")
print(analysis_df.groupby('HasCabin')['Survived'].agg(['mean', 'count']))

print("\n" + "="*50)
print("Analysis Complete!")
print("="*50)

