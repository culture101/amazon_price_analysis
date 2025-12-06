#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
from datetime import datetime

def load_featured_data(filepath):
    
    df = pd.read_csv(filepath)
    df['date_collected'] = pd.to_datetime(df['date_collected'])
    
    print("="*70)
    print("Exploratory Data Analysis (EDA)")
    print("="*70)
    print(f"\nLoading data from: {filepath}")
    print(f"Records: {len(df)}\n")
    
    return df


def perform_eda(df):
    
    print("="*70)
    print("Basic Statistics")
    print("="*70)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['date_collected'].min().date()} to {df['date_collected'].max().date()}")
    
    print("\n" + "="*70)
    print("Price Analysis")
    print("="*70)
    print(f"\nMean price: ${df['price'].mean():.2f}")
    print(f"Median price: ${df['price'].median():.2f}")
    print(f"Min price: ${df['price'].min():.2f}")
    print(f"Max price: ${df['price'].max():.2f}")
    print(f"Std deviation: ${df['price'].std():.2f}")
    
    print("\n" + "="*70)
    print("Rating Analysis")
    print("="*70)
    print(f"\nMean rating: {df['rating'].mean():.2f}/5.0")
    print(f"Median rating: {df['rating'].median():.2f}/5.0")
    print(f"Min rating: {df['rating'].min():.2f}")
    print(f"Max rating: {df['rating'].max():.2f}")
    
    print("\n" + "="*70)
    print("Top 10 Brands by Product Count")
    print("="*70)
    top_brands = df['brand'].value_counts().head(10)
    for brand, count in top_brands.items():
        avg_price = df[df['brand'] == brand]['price'].mean()
        avg_rating = df[df['brand'] == brand]['rating'].mean()
        print(f"{brand:15} | Count: {count:4} | Avg Price: ${avg_price:7.2f} | Avg Rating: {avg_rating:.2f}")
    
    print("\n" + "="*70)
    print("Category Analysis")
    print("="*70)
    category_stats = df.groupby('category').agg({
        'price': ['mean', 'min', 'max'],
        'rating': 'mean',
        'reviews_count': 'mean',
        'title': 'count'
    }).round(2)
    category_stats.columns = ['Avg Price', 'Min Price', 'Max Price', 'Avg Rating', 'Avg Reviews', 'Count']
    print("\n" + category_stats.to_string())
    
    print("\n" + "="*70)
    print("Price Category Distribution")
    print("="*70)
    print(df['price_category'].value_counts().sort_index())
    
    print("\n" + "="*70)
    print("Rating Category Distribution")
    print("="*70)
    print(df['rating_category'].value_counts().sort_index())
    
    print("\n" + "="*70)
    print("Feature Analysis")
    print("="*70)
    print(f"\nProducts with Prime: {df['has_prime'].sum()} ({df['has_prime'].mean()*100:.1f}%)")
    print(f"Products in stock: {df['in_stock'].sum()} ({df['in_stock'].mean()*100:.1f}%)")
    print(f"High rated products (>=4.5): {df['is_high_rated'].sum()} ({df['is_high_rated'].mean()*100:.1f}%)")
    print(f"Popular products: {df['is_popular'].sum()} ({df['is_popular'].mean()*100:.1f}%)")
    
    print("\n" + "="*70)
    print("Correlation Analysis")
    print("="*70)
    correlation_cols = ['price', 'rating', 'reviews_count', 'popularity_score', 'value_score', 'days_on_market']
    correlations = df[correlation_cols].corr()
    print("\nCorrelation with Price:")
    print(correlations['price'].sort_values(ascending=False))
    
    print("\nCorrelation with Rating:")
    print(correlations['rating'].sort_values(ascending=False))
    
    print("\n" + "="*70)
    print("Review Count Analysis")
    print("="*70)
    print(f"\nMean reviews: {df['reviews_count'].mean():.0f}")
    print(f"Median reviews: {df['reviews_count'].median():.0f}")
    print(f"Max reviews: {df['reviews_count'].max():.0f}")
    print(f"Products with 0 reviews: {(df['reviews_count'] == 0).sum()}")
    print(f"Products with >1000 reviews: {(df['reviews_count'] > 1000).sum()}")
    
    print("\n" + "="*70)
    print("Color Preferences")
    print("="*70)
    print(df['color'].value_counts().head(10))
    
    print("\n" + "="*70)
    print("Storage Options")
    print("="*70)
    print(df['storage'].value_counts().head(10))
    
    print("\n" + "="*70)
    print("Best Value Products (Top 10)")
    print("="*70)
    best_value = df.nlargest(10, 'value_score')[['title', 'price', 'rating', 'reviews_count', 'value_score']]
    print(best_value.to_string(index=False))
    
    print("\n" + "="*70)
    print("Most Popular Products (Top 10)")
    print("="*70)
    most_popular = df.nlargest(10, 'reviews_count')[['title', 'price', 'rating', 'reviews_count']]
    print(most_popular.to_string(index=False))
    
    print("\n" + "="*70)
    print("Most Expensive Products (Top 10)")
    print("="*70)
    expensive = df.nlargest(10, 'price')[['title', 'brand', 'category', 'price', 'rating']]
    print(expensive.to_string(index=False))


def main():
    
    input_file = os.path.join('data', 'amazon_products_featured.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        return
    
    df = load_featured_data(input_file)
    perform_eda(df)
    
    print("\n" + "="*70)
    print("EDA Complete")
    print("="*70)


if __name__ == "__main__":
    main()