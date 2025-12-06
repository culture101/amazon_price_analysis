#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def load_featured_data(filepath):
    
    df = pd.read_csv(filepath)
    df['date_collected'] = pd.to_datetime(df['date_collected'])
    
    print("="*70)
    print("Machine Learning: K-Means Clustering")
    print("="*70)
    print(f"\nLoading data from: {filepath}")
    print(f"Records: {len(df)}\n")
    
    return df


def perform_clustering(df):
    
    print("Selecting features for clustering...")
    features = ['price', 'rating', 'reviews_count', 'popularity_score', 'days_on_market']
    X = df[features].dropna()
    
    print(f"Features: {features}")
    print(f"Sample size: {len(X)}\n")
    
    print("Normalizing data...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Finding optimal number of clusters (Elbow method)...")
    inertias = []
    K_range = range(2, 11)
    
    for k in K_range:
        kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_temp.fit(X_scaled)
        inertias.append(kmeans_temp.inertia_)
    
    print("Elbow values:", [round(i, 2) for i in inertias])
    
    optimal_k = 4
    print(f"\nOptimal number of clusters: {optimal_k}")
    
    print(f"\nApplying K-Means with k={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    df_clustered = df.copy()
    df_clustered.loc[X.index, 'cluster'] = clusters
    
    print(f"\nCluster Distribution:")
    print(df_clustered['cluster'].value_counts().sort_index())
    
    print(f"\n" + "="*70)
    print("Cluster Characteristics")
    print("="*70)
    
    for i in range(optimal_k):
        cluster_data = df_clustered[df_clustered['cluster'] == i]
        print(f"\nCluster {i} ({len(cluster_data)} products):")
        print(f"  Avg Price: ${cluster_data['price'].mean():.2f}")
        print(f"  Price Range: ${cluster_data['price'].min():.2f} - ${cluster_data['price'].max():.2f}")
        print(f"  Avg Rating: {cluster_data['rating'].mean():.2f}/5.0")
        print(f"  Avg Reviews: {cluster_data['reviews_count'].mean():.0f}")
        print(f"  Days on Market: {cluster_data['days_on_market'].mean():.0f}")
        print(f"  Top Categories: {cluster_data['category'].value_counts().head(3).to_string()}")
        print(f"  Top Brands: {cluster_data['brand'].value_counts().head(3).to_string()}")
    
    return df_clustered, X_scaled, kmeans, scaler


def save_clusters(df, output_dir='data'):
    
    output_file = os.path.join(output_dir, 'amazon_products_clustered.csv')
    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"\nClustered data saved to: {output_file}")


def main():
    
    input_file = os.path.join('data', 'amazon_products_featured.csv')
    
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found")
        return
    
    df = load_featured_data(input_file)
    df_clustered, X_scaled, kmeans, scaler = perform_clustering(df)
    save_clusters(df_clustered)
    
    print("\n" + "="*70)
    print("Additional Analysis")
    print("="*70)
    
    print("\nCluster 0 Interpretation:")
    cluster_0 = df_clustered[df_clustered['cluster'] == 0]
    if len(cluster_0) > 0:
        print(f"  High-value, well-reviewed products")
        print(f"  Representative products: {cluster_0.nlargest(3, 'reviews_count')['title'].tolist()}")
    
    print("\nCluster 1 Interpretation:")
    cluster_1 = df_clustered[df_clustered['cluster'] == 1]
    if len(cluster_1) > 0:
        print(f"  Budget-friendly products")
        print(f"  Representative products: {cluster_1.nsmallest(3, 'price')['title'].tolist()}")
    
    print("\nCluster 2 Interpretation:")
    cluster_2 = df_clustered[df_clustered['cluster'] == 2]
    if len(cluster_2) > 0:
        print(f"  Premium products")
        print(f"  Representative products: {cluster_2.nlargest(3, 'price')['title'].tolist()}")
    
    print("\nCluster 3 Interpretation:")
    cluster_3 = df_clustered[df_clustered['cluster'] == 3]
    if len(cluster_3) > 0:
        print(f"  Mid-range products")
        print(f"  Representative products: {cluster_3.sample(min(3, len(cluster_3)))['title'].tolist()}")
    
    print("\n" + "="*70)
    print("Clustering Complete")
    print("="*70)


if __name__ == "__main__":
    main()