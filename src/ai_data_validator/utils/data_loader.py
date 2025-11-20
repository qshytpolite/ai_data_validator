# src/utils/data_loader.py
import pandas as pd
import json
from typing import Dict, Any
import os

class DataLoader:
    """Utility class for loading data and configuration"""
    
    @staticmethod
    def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
        """Load CSV file with common defaults for AI datasets"""
        default_kwargs = {
            'encoding': 'utf-8',
            'na_values': ['', 'NULL', 'null', 'NaN', 'nan', 'None', 'none'],
            'keep_default_na': True
        }
        default_kwargs.update(kwargs)
        
        return pd.read_csv(filepath, **default_kwargs)
    
    @staticmethod
    def load_json(filepath: str) -> Dict[str, Any]:
        """Load JSON configuration file"""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def load_validation_rules(rules_file: str) -> Dict[str, Any]:
        """Load validation rules from JSON file"""
        if not os.path.exists(rules_file):
            raise FileNotFoundError(f"Rules file not found: {rules_file}")
        
        return DataLoader.load_json(rules_file)