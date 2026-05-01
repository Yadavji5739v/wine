import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

def save_model():
    df = pd.read_csv('dataset/WineQT.csv')
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    features = df.drop(columns=['quality']).columns
    for feature in features:
        Q1 = df[feature].quantile(0.25)
        Q3 = df[feature].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[feature] = np.where(df[feature] < lower_bound, lower_bound, df[feature])
        df[feature] = np.where(df[feature] > upper_bound, upper_bound, df[feature])

    X = df.drop(columns=['quality'])
    y = df['quality']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_scaled, y)

    joblib.dump(reg, 'wine_model.pkl')
    joblib.dump(scaler, 'wine_scaler.pkl')
    print("Model and scaler saved.")

if __name__ == '__main__':
    save_model()
