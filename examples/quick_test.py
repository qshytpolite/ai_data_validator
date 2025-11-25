#!/usr/bin/env python3
"""
Quick test to verify Daily Dialog implementation works
"""
# src/ai_data_validator/examples/quick_test.py

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from datasets import load_dataset
    from ai_data_validator.utils.daily_dialog_loader import DailyDialogLoader
    
    print("🚀 Testing Daily Dialog Implementation...")
    
    # Quick load test
    loader = DailyDialogLoader()
    dataset = loader.load_dataset('train')
    df = loader.convert_to_dataframe(dataset)
    
    print("✅ Successfully loaded dataset!")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Sample conversation:")
    print(f"   {df[df['conversation_id'] == 0][['turn_number', 'text']].head(3)}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("💡 Make sure you've installed requirements: pip install datasets pandas")