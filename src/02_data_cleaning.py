#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
from datetime import datetime

def load_raw_data(filepath):
    
    df = pd.read_csv(filepath)
    df['date_collected'] = pd.to_datetime(df['date_collected'])
    
    print("="*70)
    print("Data Cleaning and Preparation")
    print("="*70)
    print(f"\nLoading data from: {filepath}")
    print(f"Initial records: {len(df)}")
    print(f"Columns: {len(df.columns)}\n")
    
    return df


def clean_data(df):
    
    df_clean = df.copy()
    
    print(f"Records before cleaning: {len(df_clean)}")
    
    duplicates = len(df_clean) - len(df_clean.drop_duplicates(subset=['title', 'price', 'brand']))
    df_clean = df_clean.drop_duplicates(subset=['title', 'price', 'brand'])
    print(f"Removed {duplicates} duplicates: {len(df_clean)} records")
    
    print("\nMissing values before:")
    print(df_clean.isnull().sum())
    
    df_clean['rating'].fillna(df_clean['rating'].median(), inplace=True)
    df_clean['reviews_count'].fillna(0, inplace=True)
    df_clean['storage'].fillna('Not specified', inplace=True)
    
    print("\nMissing values after:")
    print(df_clean.isnull().sum())
    
    df_clean['price'] = pd.to_numeric(df_clean['price'], errors='coerce')
    df_clean['rating'] = pd.to_numeric(df_clean['rating'], errors='coerce')
    df_clean['reviews_count'] = pd.to_numeric(df_clean['reviews_count'], errors='coerce').astype(int)
    
    min_price = 10
    max_price = 3000
    before = len(df_clean)
    df_clean = df_clean[(df_clean['price'] >= min_price) & (df_clean['price'] <= max_price)]
    after = len(df_clean)
    print(f"\nRemoved price anomalies: {before - after} records")
    
    df_clean = df_clean[df_clean['rating'] >= 1.0]
    df_clean = df_clean[df_clean['rating'] <= 5.0]
    
    df_clean['category'] = df_clean['category'].str.lower().str.strip()
    df_clean['brand'] = df_clean['brand'].str.upper().str.strip()
    df_clean['color'] = df_clean['color'].str.title().str.strip()
    
    print(f"\nRecords after cleaning: {len(df_clean)}")
    
    return df_clean


def main():
    
    input_file = os.path.join('data', 'amazon_products_raw.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        return
    
    df_raw = load_raw_data(input_file)
    
    df_clean = clean_data(df_raw)
    
    output_file = os.path.join('data', 'amazon_products_cleaned.csv')
    df_clean.to_csv(output_file, index=False, encoding='utf-8')
    
    print(f"\nCleaned data saved to: {output_file}")
    
    print("\n" + "="*70)
    print("Cleaned Dataset Information")
    print("="*70)
    print(f"\nFirst 5 records:")
    print(df_clean.head())
    print(f"\nPrice statistics:")
    print(df_clean['price'].describe())
    print(f"\nRating statistics:")
    print(df_clean['rating'].describe())
    print(f"\nCategory distribution:")
    print(df_clean['category'].value_counts())
    print(f"\nData types:")
    print(df_clean.dtypes)


if __name__ == "__main__":
    main()