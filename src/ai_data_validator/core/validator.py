# src/core/validator.py
from abc import ABC, abstractmethod
from typing import Dict, Any, List
import pandas as pd

class BaseValidator(ABC):
    """Base class for all validators"""
    
    def __init__(self, validator_type: str):
        self.validator_type = validator_type
    
    @abstractmethod
    def validate(self, df: pd.DataFrame, **kwargs) -> List[Dict[str, Any]]:
        """Main validation method to be implemented by subclasses.
        Should return a list of validation results."""
        pass
    
    def _format_result(self, check_name: str, result: Any) -> Dict[str, Any]:
        """Format the validation result consistently"""
        return {
            "validator_type": self.validator_type,
            "check_name": check_name,
            "result": result,
            "timestamp": pd.Timestamp.now().isoformat()
        }
    
    def get_summary(self, validation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary of validation results"""
        total_checks = len(validation_results)
        passed_checks = sum(1 for result in validation_results 
                          if result['result'].get('status') == 'PASS')
        failed_checks = sum(1 for result in validation_results 
                          if result['result'].get('status') == 'FAIL')
        warning_checks = sum(1 for result in validation_results 
                           if result['result'].get('status') == 'WARNING')
        
        return {
            "total_checks": total_checks,
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
            "warning_checks": warning_checks,
            "success_rate": passed_checks / total_checks if total_checks > 0 else 0
        }