from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import pandas as pd

def load_breast_cancer_data(split=True, test_size=0.2, random_state=152):
    data = load_breast_cancer()
    X = data.data
    y = data.target
    if split:
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    else:
        return X, y

def load_parkinsons_data(url, split=True, test_size=0.2, random_state=152):
    df = pd.read_csv(url)

    df = df.drop(columns=['name'])

    X = df.drop(columns=['status'])
    y = df['status']

    if split:
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    else:
        return X, y

#Add Universial Fitness function

#add Evaluate Models

#add trial loops