import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_squared_error, r2_score

def main():
    print("--- Starting Wine Quality Analysis ---")
    
    # 1. Load Data
    data_path = "dataset/WineQT.csv"
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return
        
    df = pd.read_csv(data_path)
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # If there's an ID column, drop it
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    # Create an output directory for plots
    os.makedirs("output_plots", exist_ok=True)
    
    # 2. Handle Missing Values
    # Assuming some values might be NaN (as user noted they were randomly removed)
    if df.isnull().sum().sum() > 0:
        print("Missing values found. Imputing with median...")
        imputer = SimpleImputer(strategy='median')
        df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
        df = df_imputed
    else:
        print("No missing values found.")
        
    # 3. Exploratory Data Analysis (EDA)
    print("Generating EDA visualizations...")
    
    # Distribution of quality
    plt.figure(figsize=(8, 5))
    sns.countplot(x='quality', data=df, palette='viridis')
    plt.title('Distribution of Wine Quality')
    plt.xlabel('Quality Score')
    plt.ylabel('Count')
    plt.savefig('output_plots/quality_distribution.png')
    plt.close()
    
    # Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Matrix of Physicochemical Features')
    plt.savefig('output_plots/correlation_heatmap.png')
    plt.close()
    
    # Boxplot for Outliers
    plt.figure(figsize=(15, 8))
    sns.boxplot(data=df.drop(columns=['quality']), orient="h", palette="Set2")
    plt.title("Boxplot of Physicochemical Features (Outlier Detection)")
    plt.savefig('output_plots/features_boxplot.png')
    plt.close()
    
    # 4. Outlier Handling (Using IQR on training features)
    print("Capping outliers using the IQR method...")
    features = df.drop(columns=['quality']).columns
    for feature in features:
        Q1 = df[feature].quantile(0.25)
        Q3 = df[feature].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[feature] = np.where(df[feature] < lower_bound, lower_bound, df[feature])
        df[feature] = np.where(df[feature] > upper_bound, upper_bound, df[feature])
        
    # 5. Modeling - Classification Task
    print("\n--- Classification Task ---")
    # Convert quality to categories: < 5 (Poor), 5-6 (Normal), >= 7 (Excellent)
    def categorize_quality(q):
        if q < 5: return 0 # Poor
        elif q <= 6: return 1 # Normal
        else: return 2 # Excellent
        
    df['quality_category'] = df['quality'].apply(categorize_quality)
    
    X_cls = df.drop(columns=['quality', 'quality_category'])
    y_cls = df['quality_category']
    
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls)
    
    scaler = StandardScaler()
    X_train_c_scaled = scaler.fit_transform(X_train_c)
    X_test_c_scaled = scaler.transform(X_test_c)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_c_scaled, y_train_c)
    y_pred_c = clf.predict(X_test_c_scaled)
    
    print("Classification Report (Random Forest Classifier):")
    # Target names: 0=Poor, 1=Normal, 2=Excellent
    print(classification_report(y_test_c, y_pred_c, target_names=["Poor", "Normal", "Excellent"], zero_division=0))
    
    # Feature Importance for Classification
    feature_importances = pd.Series(clf.feature_importances_, index=X_cls.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_importances, y=feature_importances.index, palette='viridis')
    plt.title('Feature Importances (Classification)')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('output_plots/feature_importance_cls.png')
    plt.close()
    
    # 6. Modeling - Regression Task
    print("\n--- Regression Task ---")
    X_reg = df.drop(columns=['quality', 'quality_category'])
    y_reg = df['quality']
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    
    X_train_r_scaled = scaler.fit_transform(X_train_r)
    X_test_r_scaled = scaler.transform(X_test_r)
    
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_r_scaled, y_train_r)
    y_pred_r = reg.predict(X_test_r_scaled)
    
    mse = mean_squared_error(y_test_r, y_pred_r)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_r, y_pred_r)
    
    print(f"Regression Performance (Random Forest Regressor):")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    print("\n--- Analysis Complete! Artifacts saved to output_plots/ ---")

if __name__ == "__main__":
    main()
