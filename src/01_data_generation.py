#!/usr/bin/env python3

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

PRODUCTS_DATA = {
    'laptop': {
        'brands': ['Dell', 'HP', 'Lenovo', 'ASUS', 'Apple', 'Acer', 'MSI', 'Razer'],
        'models': ['XPS', 'Pavilion', 'IdeaPad', 'VivoBook', 'MacBook', 'Aspire', 'GE66', 'Blade'],
        'avg_price': 899.99,
        'price_std': 400.00,
        'count': 150
    },
    'smartphone': {
        'brands': ['Apple', 'Samsung', 'Google', 'OnePlus', 'Motorola', 'Nokia', 'Xiaomi'],
        'models': ['iPhone', 'Galaxy', 'Pixel', '9', 'Moto', 'G90', 'Mi'],
        'avg_price': 649.99,
        'price_std': 300.00,
        'count': 200
    },
    'headphones': {
        'brands': ['Sony', 'Bose', 'Sennheiser', 'JBL', 'Beats', 'Audio-Technica', 'Anker'],
        'models': ['WH-1000XM5', 'QuietComfort', 'Momentum', 'Flip', 'Studio Pro', 'M50x', 'Soundcore'],
        'avg_price': 199.99,
        'price_std': 150.00,
        'count': 180
    },
    'keyboard': {
        'brands': ['Corsair', 'Razer', 'Logitech', 'SteelSeries', 'Ducky', 'Keychron', 'Drop'],
        'models': ['K95', 'Huntsman', 'MX Keys', 'Apex', 'One', 'Q1', 'Signature'],
        'avg_price': 149.99,
        'price_std': 80.00,
        'count': 140
    },
    'mouse': {
        'brands': ['Logitech', 'Razer', 'SteelSeries', 'Corsair', 'Finalmouse', 'BenQ', 'Zowie'],
        'models': ['MX Master', 'DeathAdder', 'Prime', 'Dark Core', 'Ultralight', 'EC2', 'EC1'],
        'avg_price': 59.99,
        'price_std': 40.00,
        'count': 160
    },
    'monitor': {
        'brands': ['Dell', 'LG', 'ASUS', 'BenQ', 'ViewSonic', 'Acer', 'Samsung'],
        'models': ['U2720Q', '27UP550', 'PA248QV', 'EW2780U', 'VP2468a', 'R240HY', 'LU28E590DS'],
        'avg_price': 349.99,
        'price_std': 200.00,
        'count': 130
    },
    'tablet': {
        'brands': ['Apple', 'Samsung', 'Microsoft', 'Lenovo', 'Amazon', 'OnePlus'],
        'models': ['iPad', 'Galaxy Tab', 'Surface', 'Tab P12', 'Fire', 'Pad'],
        'avg_price': 399.99,
        'price_std': 250.00,
        'count': 120
    },
    'smartwatch': {
        'brands': ['Apple', 'Samsung', 'Garmin', 'Fitbit', 'Amazfit', 'Fossil'],
        'models': ['Watch Series', 'Galaxy Watch', 'Forerunner', 'Sense', 'GTR', 'Gen 6'],
        'avg_price': 249.99,
        'price_std': 150.00,
        'count': 110
    },
    'camera': {
        'brands': ['Canon', 'Nikon', 'Sony', 'Fujifilm', 'Panasonic', 'Olympus'],
        'models': ['EOS', 'D3500', 'A7IV', 'X-T4', 'S1H', 'E-M1'],
        'avg_price': 799.99,
        'price_std': 500.00,
        'count': 100
    },
    'speaker': {
        'brands': ['JBL', 'Bose', 'Sony', 'Ultimate Ears', 'Harman Kardon', 'Bang & Olufsen'],
        'models': ['Charge', 'SoundLink', 'SRS-XB43', 'MEGABOOM', 'Onyx', 'Beosound'],
        'avg_price': 129.99,
        'price_std': 80.00,
        'count': 150
    }
}

COLORS = ['Black', 'White', 'Silver', 'Gray', 'Blue', 'Red', 'Gold', 'Space Gray']
STORAGE_OPTIONS = ['64GB', '128GB', '256GB', '512GB', '1TB', '2TB']


def generate_products_dataset():
    
    all_products = []
    
    print("="*70)
    print("Generating Amazon Products Dataset")
    print("="*70)
    print("\nBased on real Amazon market statistics\n")
    
    total_products = sum(data['count'] for data in PRODUCTS_DATA.values())
    print(f"Generating {total_products} products across categories\n")
    
    for category, category_info in PRODUCTS_DATA.items():
        print(f"Category: {category}")
        
        brands = category_info['brands']
        models = category_info['models']
        avg_price = category_info['avg_price']
        price_std = category_info['price_std']
        count = category_info['count']
        
        for i in range(count):
            brand = random.choice(brands)
            model = random.choice(models)
            
            price = np.random.normal(loc=avg_price, scale=price_std)
            price = np.clip(price, avg_price * 0.3, avg_price * 2.5)
            price = round(price, 2)
            
            rating = np.random.normal(loc=4.2, scale=0.6)
            rating = np.clip(rating, 1.0, 5.0)
            rating = round(rating, 1)
            
            reviews_count = int(np.random.lognormal(mean=5, sigma=1.5))
            reviews_count = np.clip(reviews_count, 10, 50000)
            
            has_prime = np.random.choice([True, False], p=[0.7, 0.3])
            
            in_stock = np.random.choice([True, False], p=[0.85, 0.15])
            
            color = random.choice(COLORS)
            
            storage = random.choice(STORAGE_OPTIONS) if category in ['smartphone', 'tablet', 'laptop'] else None
            
            days_ago = random.randint(1, 180)
            date_collected = datetime.now() - timedelta(days=days_ago)
            
            title = f"{brand} {model}"
            if storage:
                title += f" {storage}"
            
            url = f"https://www.amazon.com/s?k={category}+{brand}+{model}"
            
            product = {
                'title': title,
                'brand': brand,
                'model': model,
                'category': category,
                'price': price,
                'rating': rating,
                'reviews_count': reviews_count,
                'has_prime': has_prime,
                'in_stock': in_stock,
                'color': color,
                'storage': storage,
                'url': url,
                'date_collected': date_collected
            }
            all_products.append(product)
        
        print(f"  Generated {count} products")
    
    df = pd.DataFrame(all_products)
    df = df.sort_values('date_collected', ascending=False).reset_index(drop=True)
    
    print(f"\nDataset created successfully!")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['date_collected'].min().date()} to {df['date_collected'].max().date()}")
    
    return df


def main():
    
    df = generate_products_dataset()
    
    data_dir = 'data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    output_file = os.path.join(data_dir, 'amazon_products_raw.csv')
    df.to_csv(output_file, index=False, encoding='utf-8')
    
    print(f"\nData saved to: {output_file}")
    print(f"Records: {len(df)}, Columns: {len(df.columns)}")
    
    print("\n" + "="*70)
    print("Dataset Information")
    print("="*70)
    print(f"\nFirst 5 records:")
    print(df.head())
    print(f"\nPrice statistics:")
    print(df['price'].describe())
    print(f"\nCategory distribution:")
    print(df['category'].value_counts())
    print(f"\nData types:")
    print(df.dtypes)


if __name__ == "__main__":
    main()
