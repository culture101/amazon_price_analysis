#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
from datetime import datetime

def load_cleaned_data(filepath):
    
    df = pd.read_csv(filepath)
    df['date_collected'] = pd.to_datetime(df['date_collected'])
    
    print("="*70)
    print("Feature Engineering")
    print("="*70)
    print(f"\nLoading data from: {filepath}")
    print(f"Records: {len(df)}\n")
    
    return df


def create_features(df):
    
    df_feat = df.copy()
    
    df_feat['days_on_market'] = (datetime.now() - df_feat['date_collected']).dt.days
    print("Created: days_on_market")
    
    df_feat['price_category'] = pd.cut(df_feat['price'],
                                        bins=[0, 100, 300, 800, 5000],
                                        labels=['Budget', 'Mid-range', 'Premium', 'Luxury'])
    print("Created: price_category")
    
    df_feat['rating_category'] = pd.cut(df_feat['rating'],
                                         bins=[0, 3.0, 4.0, 4.5, 5.0],
                                         labels=['Low', 'Average', 'Good', 'Excellent'])
    print("Created: rating_category")
    
    df_feat['popularity_score'] = df_feat['reviews_count'] / df_feat['reviews_count'].max() * 100
    df_feat['popularity_score'] = df_feat['popularity_score'].round(2)
    print("Created: popularity_score")
    
    df_feat['value_score'] = (df_feat['rating'] / 5.0 * 50) + \
                             (df_feat['popularity_score'] / 100.0 * 50)
    df_feat['value_score'] = df_feat['value_score'].round(2)
    print("Created: value_score")
    
    df_feat['price_per_rating'] = df_feat['price'] / df_feat['rating']
    df_feat['price_per_rating'] = df_feat['price_per_rating'].round(2)
    print("Created: price_per_rating")
    
    df_feat['has_reviews'] = (df_feat['reviews_count'] > 0).astype(int)
    print("Created: has_reviews")
    
    df_feat['prime_and_in_stock'] = ((df_feat['has_prime'] == True) & 
                                      (df_feat['in_stock'] == True)).astype(int)
    print("Created: prime_and_in_stock")
    
    brand_price_avg = df_feat.groupby('brand')['price'].transform('mean')
    df_feat['price_vs_brand_avg'] = df_feat['price'] - brand_price_avg
    df_feat['price_vs_brand_avg'] = df_feat['price_vs_brand_avg'].round(2)
    print("Created: price_vs_brand_avg")
    
    category_avg_rating = df_feat.groupby('category')['rating'].transform('mean')
    df_feat['rating_vs_category_avg'] = df_feat['rating'] - category_avg_rating
    df_feat['rating_vs_category_avg'] = df_feat['rating_vs_category_avg'].round(3)
    print("Created: rating_vs_category_avg")
    
    df_feat['is_high_rated'] = (df_feat['rating'] >= 4.5).astype(int)
    print("Created: is_high_rated")
    
    df_feat['is_popular'] = (df_feat['reviews_count'] >= df_feat['reviews_count'].quantile(0.75)).astype(int)
    print("Created: is_popular")
    
    print(f"\nTotal features created: 11")
    
    return df_feat


def main():
    
    input_file = os.path.join('data', 'amazon_products_cleaned.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        return
    
    df_clean = load_cleaned_data(input_file)
    
    df_feat = create_features(df_clean)
    
    output_file = os.path.join('data', 'amazon_products_featured.csv')
    df_feat.to_csv(output_file, index=False, encoding='utf-8')
    
    print(f"\nFeatures dataset saved to: {output_file}")
    
    print("\n" + "="*70)
    print("Featured Dataset Information")
    print("="*70)
    print(f"\nFirst 5 records:")
    print(df_feat[['title', 'price', 'rating', 'popularity_score', 'value_score']].head())
    print(f"\nNew feature statistics:")
    print(df_feat[['days_on_market', 'popularity_score', 'value_score', 'price_per_rating']].describe())
    print(f"\nCategory distribution:")
    print(df_feat['price_category'].value_counts())
    print(f"\nRating category distribution:")
    print(df_feat['rating_category'].value_counts())
    print(f"\nTotal columns: {len(df_feat.columns)}")


if __name__ == "__main__":
    main()