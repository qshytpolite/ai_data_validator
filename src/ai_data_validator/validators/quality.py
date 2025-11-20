# src/validators/quality.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from scipy import stats
from ..core.validator import BaseValidator

class QualityValidator(BaseValidator):
    """Validator for data quality metrics relevant to AI training"""
    
    def __init__(self):
        super().__init__("quality")
    
    def validate(self, df: pd.DataFrame, **kwargs) -> List[Dict[str, Any]]:
        """Run all quality validations"""
        results = []
        
        # Check class balance if target column specified
        target_column = kwargs.get('target_column')
        if target_column:
            results.append(self.check_class_balance(df, target_column))
        
        # Check feature correlation
        correlation_threshold = kwargs.get('correlation_threshold', 0.9)
        results.append(self.check_feature_correlation(df, correlation_threshold))
        
        # Check outliers
        outlier_method = kwargs.get('outlier_method', 'iqr')
        results.append(self.check_outliers(df, outlier_method))
        
        return results
    
    def check_class_balance(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """Check balance of target variable for classification tasks"""
        if target_column not in df.columns:
            return self._format_result("class_balance", {"error": f"Column {target_column} not found"})
        
        value_counts = df[target_column].value_counts()
        total = value_counts.sum()
        proportions = value_counts / total
        
        # Calculate imbalance ratio (max class / min class)
        imbalance_ratio = proportions.max() / proportions.min() if proportions.min() > 0 else float('inf')
        
        result = {
            "class_distribution": proportions.to_dict(),
            "imbalance_ratio": imbalance_ratio,
            "total_samples": total,
            "status": "PASS" if imbalance_ratio < 10 else "WARNING",
            "threshold": 10
        }
        
        return self._format_result("class_balance", result)
    
    def check_feature_correlation(self, df: pd.DataFrame, threshold: float = 0.9) -> Dict[str, Any]:
        """Check for highly correlated features that might cause multicollinearity"""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return self._format_result("feature_correlation", {"message": "No numeric columns found"})
        
        correlation_matrix = numeric_df.corr().abs()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if correlation_matrix.iloc[i, j] > threshold:
                    high_corr_pairs.append({
                        'feature_1': correlation_matrix.columns[i],
                        'feature_2': correlation_matrix.columns[j],
                        'correlation': correlation_matrix.iloc[i, j]
                    })
        
        result = {
            "high_correlation_threshold": threshold,
            "highly_correlated_pairs": high_corr_pairs,
            "status": "PASS" if len(high_corr_pairs) == 0 else "WARNING"
        }
        
        return self._format_result("feature_correlation", result)
    
    def check_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> Dict[str, Any]:
        """Detect outliers in numeric columns"""
        numeric_df = df.select_dtypes(include=[np.number])
        results = {}
        
        for col in numeric_df.columns:
            non_null_data = numeric_df[col].dropna()
            if len(non_null_data) == 0:
                continue
            
            if method == 'iqr':
                Q1 = non_null_data.quantile(0.25)
                Q3 = non_null_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (non_null_data < lower_bound) | (non_null_data > upper_bound)
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(non_null_data))
                outliers = z_scores > 3
            
            outlier_ratio = outliers.mean()
            
            results[col] = {
                "outlier_ratio": outlier_ratio,
                "outlier_count": outliers.sum(),
                "method": method,
                "status": "PASS" if outlier_ratio < 0.05 else "WARNING",
                "threshold": 0.05
            }
        
        return self._format_result("outliers", results)