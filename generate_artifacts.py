import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import nbformat as nbf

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

def generate_notebook():
    nb = nbf.v4.new_notebook()

    text_intro = """# Wine Quality Analysis & Model Training
This notebook contains the code to load the `WineQT.csv` dataset, perform EDA, preprocess the data, and train a predictive model."""
    
    code_imports = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib"""

    code_load = """# Load the dataset
df = pd.read_csv('dataset/WineQT.csv')
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])
df.head()"""

    code_eda = """# EDA - Distribution of Quality
plt.figure(figsize=(8, 5))
sns.countplot(x='quality', data=df)
plt.title('Distribution of Wine Quality')
plt.show()"""

    code_preprocess = """# Handle Outliers using IQR
features = df.drop(columns=['quality']).columns
for feature in features:
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[feature] = np.where(df[feature] < lower_bound, lower_bound, df[feature])
    df[feature] = np.where(df[feature] > upper_bound, upper_bound, df[feature])"""

    code_train = """# Train Model
X = df.drop(columns=['quality'])
y = df['quality']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")"""

    code_save = """# Save Model & Scaler for Dashboard
joblib.dump(model, 'wine_model.pkl')
joblib.dump(scaler, 'wine_scaler.pkl')
print("Model saved to wine_model.pkl and scaler to wine_scaler.pkl")"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(text_intro),
        nbf.v4.new_code_cell(code_imports),
        nbf.v4.new_code_cell(code_load),
        nbf.v4.new_code_cell(code_eda),
        nbf.v4.new_code_cell(code_preprocess),
        nbf.v4.new_code_cell(code_train),
        nbf.v4.new_code_cell(code_save)
    ]

    with open('train_model.ipynb', 'w') as f:
        nbf.write(nb, f)
    print("Jupyter Notebook created at train_model.ipynb")

if __name__ == '__main__':
    save_model()
    generate_notebook()
