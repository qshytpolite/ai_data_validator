# src/validators/format.py
import pandas as pd
import numpy as np
import re
from datetime import datetime
from typing import Dict, List, Any, Union
from ..core.validator import BaseValidator

class FormatValidator(BaseValidator):
    """Validator for data format and type checks"""
    
    def __init__(self):
        super().__init__("format")
    
    def validate(self, df: pd.DataFrame, **kwargs) -> List[Dict[str, Any]]:
        """Run all format validations"""
        results = []
        
        # Check data types if specified
        expected_types = kwargs.get('expected_types')
        if expected_types:
            results.append(self.check_data_types(df, expected_types))
        
        # Check string patterns if specified
        pattern_rules = kwargs.get('pattern_rules')
        if pattern_rules:
            results.append(self.check_string_patterns(df, pattern_rules))
        
        # Check date formats if specified
        date_columns = kwargs.get('date_columns')
        if date_columns:
            date_format = kwargs.get('date_format')
            results.append(self.check_date_format(df, date_columns, date_format))
        
        return results
    
    def check_data_types(self, df: pd.DataFrame, expected_types: Dict[str, str]) -> Dict[str, Any]:
        """Check if columns have expected data types"""
        results = {}
        
        for col, expected_type in expected_types.items():
            if col not in df.columns:
                continue
                
            actual_type = str(df[col].dtype)
            type_match = self._check_type_compatibility(actual_type, expected_type)
            
            results[col] = {
                "expected_type": expected_type,
                "actual_type": actual_type,
                "status": "PASS" if type_match else "FAIL"
            }
        
        return self._format_result("data_types", results)
    
    def _check_type_compatibility(self, actual: str, expected: str) -> bool:
        """Check compatibility between actual and expected data types"""
        type_mapping = {
            'numeric': ['int64', 'float64', 'int32', 'float32'],
            'text': ['object', 'string'],
            'datetime': ['datetime64[ns]'],
            'categorical': ['category']
        }
        
        if expected in type_mapping:
            return actual in type_mapping[expected]
        return actual == expected
    
    def check_string_patterns(self, df: pd.DataFrame, pattern_rules: Dict[str, str]) -> Dict[str, Any]:
        """Validate string columns against regex patterns"""
        results = {}
        
        for col, pattern in pattern_rules.items():
            if col not in df.columns or df[col].dtype != 'object':
                continue
                
            # Remove NaN values for validation
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                continue
                
            pattern_matches = non_null_data.astype(str).str.match(pattern)
            match_ratio = pattern_matches.mean()
            
            results[col] = {
                "pattern": pattern,
                "match_ratio": match_ratio,
                "non_matching_count": (~pattern_matches).sum(),
                "status": "PASS" if match_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("string_patterns", results)
    
    def check_date_format(self, df: pd.DataFrame, date_columns: List[str], date_format: str = None) -> Dict[str, Any]:
        """Validate date format in specified columns"""
        results = {}
        
        for col in date_columns:
            if col not in df.columns:
                continue
                
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                continue
            
            valid_dates = 0
            for value in non_null_data:
                try:
                    if date_format:
                        datetime.strptime(str(value), date_format)
                    else:
                        pd.to_datetime(value)
                    valid_dates += 1
                except (ValueError, TypeError):
                    pass
            
            valid_ratio = valid_dates / len(non_null_data) if len(non_null_data) > 0 else 0
            
            results[col] = {
                "date_format": date_format or "auto",
                "valid_ratio": valid_ratio,
                "invalid_count": len(non_null_data) - valid_dates,
                "status": "PASS" if valid_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("date_format", results)