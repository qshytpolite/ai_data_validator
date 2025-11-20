# src/validators/completeness.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from ..core.validator import BaseValidator

class CompletenessValidator(BaseValidator):
    """Validator for data completeness checks"""
    
    def __init__(self):
        super().__init__("completeness")
    
    def validate(self, df: pd.DataFrame, **kwargs) -> List[Dict[str, Any]]:
        """Run all completeness validations"""
        results = []
        
        # Check required columns if specified
        required_columns = kwargs.get('required_columns')
        if required_columns:
            results.append(self.check_required_columns(df, required_columns))
        
        # Check missing values
        columns_to_check = kwargs.get('columns')
        results.append(self.check_missing_values(df, columns_to_check))
        
        # Check empty records
        results.append(self.check_empty_records(df))
        
        return results
    
    def check_missing_values(self, df: pd.DataFrame, columns: List[str] = None) -> Dict[str, Any]:
        """Check for missing values in specified columns"""
        if columns is None:
            columns = df.columns
        
        results = {}
        for col in columns:
            null_count = df[col].isnull().sum()
            total_count = len(df)
            completeness_ratio = 1 - (null_count / total_count) if total_count > 0 else 0
            
            results[col] = {
                "null_count": null_count,
                "completeness_ratio": completeness_ratio,
                "status": "PASS" if completeness_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("missing_values", results)
    
    def check_empty_records(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for completely empty records"""
        empty_records = df.isnull().all(axis=1).sum()
        total_records = len(df)
        empty_ratio = empty_records / total_records if total_records > 0 else 0
        
        result = {
            "empty_records": empty_records,
            "total_records": total_records,
            "empty_ratio": empty_ratio,
            "status": "PASS" if empty_ratio < 0.01 else "FAIL",
            "threshold": 0.01
        }
        
        return self._format_result("empty_records", result)
    
    def check_required_columns(self, df: pd.DataFrame, required_columns: List[str]) -> Dict[str, Any]:
        """Check if all required columns are present"""
        missing_columns = [col for col in required_columns if col not in df.columns]
        present_columns = [col for col in required_columns if col in df.columns]
        
        result = {
            "required_columns": required_columns,
            "missing_columns": missing_columns,
            "present_columns": present_columns,
            "coverage_ratio": len(present_columns) / len(required_columns) if required_columns else 1.0,
            "status": "PASS" if not missing_columns else "FAIL"
        }
        
        return self._format_result("required_columns", result)