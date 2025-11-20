# src/validators/consistency.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Set
from ..core.validator import BaseValidator

class ConsistencyValidator(BaseValidator):
    """Validator for data consistency checks"""
    
    def __init__(self):
        super().__init__("consistency")
    
    def validate(self, df: pd.DataFrame, **kwargs) -> List[Dict[str, Any]]:
        """Run all consistency validations"""
        results = []
        
        # Check value ranges if specified
        range_rules = kwargs.get('range_rules')
        if range_rules:
            results.append(self.check_value_ranges(df, range_rules))
        
        # Check categorical values if specified
        allowed_values = kwargs.get('allowed_values')
        if allowed_values:
            results.append(self.check_categorical_values(df, allowed_values))
        
        # Check foreign key relations if specified
        relations = kwargs.get('relations')
        if relations:
            results.append(self.check_foreign_key_relations(df, relations))
        
        return results
    
    def check_value_ranges(self, df: pd.DataFrame, range_rules: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Check if numeric values fall within expected ranges"""
        results = {}
        
        for col, ranges in range_rules.items():
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                continue
            
            min_val = ranges.get('min', -np.inf)
            max_val = ranges.get('max', np.inf)
            
            in_range = (non_null_data >= min_val) & (non_null_data <= max_val)
            in_range_ratio = in_range.mean()
            
            results[col] = {
                "expected_min": min_val,
                "expected_max": max_val,
                "actual_min": non_null_data.min(),
                "actual_max": non_null_data.max(),
                "in_range_ratio": in_range_ratio,
                "out_of_range_count": (~in_range).sum(),
                "status": "PASS" if in_range_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("value_ranges", results)
    
    def check_categorical_values(self, df: pd.DataFrame, allowed_values: Dict[str, List]) -> Dict[str, Any]:
        """Check if categorical values are from allowed set"""
        results = {}
        
        for col, allowed in allowed_values.items():
            if col not in df.columns:
                continue
                
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                continue
            
            allowed_set = set(allowed)
            valid_values = non_null_data.isin(allowed_set)
            valid_ratio = valid_values.mean()
            
            invalid_values = non_null_data[~valid_values].unique().tolist()
            
            results[col] = {
                "allowed_values": allowed,
                "valid_ratio": valid_ratio,
                "invalid_values": invalid_values[:10],  # Limit output
                "invalid_count": (~valid_values).sum(),
                "status": "PASS" if valid_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("categorical_values", results)
    
    def check_foreign_key_relations(self, df: pd.DataFrame, relations: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Check foreign key relationships between columns/tables"""
        results = {}
        
        for relation_name, relation_config in relations.items():
            source_col = relation_config['source_column']
            target_df = relation_config['target_dataframe']
            target_col = relation_config['target_column']
            
            if source_col not in df.columns:
                continue
                
            source_values = set(df[source_col].dropna().unique())
            target_values = set(target_df[target_col].dropna().unique())
            
            missing_values = source_values - target_values
            coverage_ratio = 1 - (len(missing_values) / len(source_values)) if source_values else 1.0
            
            results[relation_name] = {
                "source_column": source_col,
                "target_column": target_col,
                "missing_values": list(missing_values)[:10],  # Limit output
                "coverage_ratio": coverage_ratio,
                "status": "PASS" if coverage_ratio >= 0.95 else "FAIL",
                "threshold": 0.95
            }
        
        return self._format_result("foreign_key_relations", results)