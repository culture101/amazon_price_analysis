#!/usr/bin/env python3

import os
import sys
import subprocess
from datetime import datetime

def run_script(script_name, script_path):
    
    print(f"\n{'='*70}")
    print(f"STEP: {script_name}")
    print(f"{'='*70}\n")
    
    try:
        result = subprocess.run([sys.executable, script_path])
        if result.returncode != 0:
            print(f"\nError running {script_name}")
            return False
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False


def main():
    
    print("\n" + "="*70)
    print("AMAZON PRICE ANALYSIS PROJECT")
    print("="*70)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    scripts = [
        ("Data Generation", "src/01_data_generation.py"),
        ("Data Cleaning", "src/02_data_cleaning.py"),
        ("Feature Engineering", "src/03_feature_engineering.py"),
        ("Exploratory Data Analysis", "src/04_eda_analysis.py"),
        ("K-Means Clustering", "src/05_clustering.py"),
        ("Decision Tree Classification", "src/06_classification.py"),
        ("Data Visualization", "src/07_visualization.py"),
    ]
    
    successful = []
    failed = []
    
    for script_name, script_file in scripts:
        
        if not os.path.exists(script_file):
            print(f"Warning: {script_file} not found. Skipping...")
            failed.append(script_name)
            continue
        
        if run_script(script_name, script_file):
            successful.append(script_name)
        else:
            failed.append(script_name)
    
    print(f"\n\n{'='*70}")
    print("PROJECT SUMMARY")
    print(f"{'='*70}\n")
    
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"Successful steps ({len(successful)}):")
    for step in successful:
        print(f"  OK {step}")
    
    if failed:
        print(f"\nFailed steps ({len(failed)}):")
        for step in failed:
            print(f"  FAIL {step}")
    
    print(f"\n{'='*70}")
    print("Output Files:")
    print(f"{'='*70}")
    
    data_dir = 'data'
    if os.path.exists(data_dir):
        print(f"\nData files in '{data_dir}':")
        for file in sorted(os.listdir(data_dir)):
            filepath = os.path.join(data_dir, file)
            if os.path.isfile(filepath):
                size = os.path.getsize(filepath) / 1024
                print(f"  - {file} ({size:.1f} KB)")
    
    output_dir = 'outputs'
    if os.path.exists(output_dir):
        print(f"\nVisualizations in '{output_dir}':")
        for file in sorted(os.listdir(output_dir)):
            filepath = os.path.join(output_dir, file)
            if os.path.isfile(filepath):
                size = os.path.getsize(filepath) / 1024
                print(f"  - {file} ({size:.1f} KB)")
    
    print(f"\n{'='*70}")
    print("PROJECT COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()