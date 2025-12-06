#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def load_clustered_data(filepath):
    
    df = pd.read_csv(filepath)
    df['date_collected'] = pd.to_datetime(df['date_collected'])
    
    print("="*70)
    print("Machine Learning: Decision Tree Classification")
    print("="*70)
    print(f"\nLoading data from: {filepath}")
    print(f"Records: {len(df)}\n")
    
    return df


def prepare_classification(df):
    
    print("Creating target variable...")
    median_rating = df['rating'].median()
    df['is_high_rated'] = (df['rating'] >= median_rating).astype(int)
    
    print(f"Target: Predicting high-rated products (rating >= {median_rating})")
    print(f"Positive class (high-rated): {(df['is_high_rated']==1).sum()} products")
    print(f"Negative class (low-rated): {(df['is_high_rated']==0).sum()} products\n")
    
    return df


def train_classifier(df):
    
    print("Selecting features for classification...")
    feature_cols = ['price', 'reviews_count', 'popularity_score', 'days_on_market', 'has_prime']
    
    X = df[feature_cols].copy()
    y = df['is_high_rated'].copy()
    
    print(f"Features: {feature_cols}")
    print(f"Sample size: {len(X)}\n")
    
    print("Normalizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Splitting data: 80% train, 20% test...\n")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples\n")
    
    print("Training Decision Tree model...")
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
    dt.fit(X_train, y_train)
    
    print("Model trained successfully\n")
    
    return dt, X_train, X_test, y_train, y_test, scaler, feature_cols


def evaluate_classifier(dt, X_train, X_test, y_train, y_test):
    
    print("="*70)
    print("Model Evaluation")
    print("="*70)
    
    y_train_pred = dt.predict(X_train)
    y_test_pred = dt.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"\nAccuracy on Training Set: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Accuracy on Test Set: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    print("\n" + "="*70)
    print("Classification Report (Test Set)")
    print("="*70 + "\n")
    print(classification_report(y_test, y_test_pred, target_names=['Low-rated', 'High-rated']))
    
    print("="*70)
    print("Confusion Matrix")
    print("="*70)
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"\n                Predicted")
    print(f"                Negative  Positive")
    print(f"Actual Negative    {cm[0,0]:4}      {cm[0,1]:4}")
    print(f"Actual Positive    {cm[1,0]:4}      {cm[1,1]:4}")
    
    print("\n" + "="*70)
    print("Feature Importance")
    print("="*70 + "\n")
    
    feature_importance = pd.DataFrame({
        'feature': ['price', 'reviews_count', 'popularity_score', 'days_on_market', 'has_prime'],
        'importance': dt.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.iterrows():
        print(f"{row['feature']:20} | Importance: {row['importance']:.4f}")
    
    return test_accuracy


def analyze_predictions(df, dt, scaler, feature_cols):
    
    print("\n" + "="*70)
    print("Sample Predictions")
    print("="*70)
    
    sample_indices = df.nlargest(5, 'rating').index
    samples = df.loc[sample_indices, feature_cols].copy()
    samples_scaled = scaler.transform(samples)
    predictions = dt.predict(samples_scaled)
    
    print("\nTop 5 highest-rated products:")
    for i, idx in enumerate(sample_indices):
        title = df.loc[idx, 'title']
        actual_rating = df.loc[idx, 'rating']
        actual_class = df.loc[idx, 'is_high_rated']
        predicted_class = predictions[i]
        
        print(f"\n{i+1}. {title}")
        print(f"   Rating: {actual_rating:.2f}")
        print(f"   Actual class: {'High-rated' if actual_class else 'Low-rated'}")
        print(f"   Predicted: {'High-rated' if predicted_class else 'Low-rated'}")


def main():
    
    input_file = os.path.join('data', 'amazon_products_clustered.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        return
    
    df = load_clustered_data(input_file)
    df = prepare_classification(df)
    dt, X_train, X_test, y_train, y_test, scaler, feature_cols = train_classifier(df)
    test_accuracy = evaluate_classifier(dt, X_train, X_test, y_train, y_test)
    analyze_predictions(df, dt, scaler, feature_cols)
    
    print("\n" + "="*70)
    print("Classification Complete")
    print("="*70)


if __name__ == "__main__":
    main()