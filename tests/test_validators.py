# tests/test_validators.py
import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from validators.completeness import CompletenessValidator
from validators.format import FormatValidator
from validators.consistency import ConsistencyValidator

class TestValidators(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.sample_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'name': ['Alice', 'Bob', None, 'David', 'Eve'],
            'age': [25, 30, 35, None, 40],
            'score': [85.5, 92.0, 78.5, 88.0, 95.5],
            'category': ['A', 'B', 'A', 'C', 'B']
        })
    
    def test_completeness_missing_values(self):
        validator = CompletenessValidator()
        result = validator.check_missing_values(self.sample_data)
        
        self.assertIn('name', result['result'])
        self.assertEqual(result['result']['name']['null_count'], 1)
    
    def test_completeness_required_columns(self):
        validator = CompletenessValidator()
        result = validator.check_required_columns(self.sample_data, ['id', 'name', 'age'])
        
        self.assertEqual(result['result']['status'], 'PASS')
        self.assertEqual(result['result']['coverage_ratio'], 1.0)
    
    def test_format_data_types(self):
        validator = FormatValidator()
        expected_types = {
            'id': 'int64',
            'name': 'text',
            'age': 'numeric',
            'score': 'numeric'
        }
        result = validator.check_data_types(self.sample_data, expected_types)
        
        self.assertEqual(result['result']['id']['status'], 'PASS')
    
    def test_consistency_value_ranges(self):
        validator = ConsistencyValidator()
        range_rules = {
            'age': {'min': 0, 'max': 150},
            'score': {'min': 0, 'max': 100}
        }
        result = validator.check_value_ranges(self.sample_data, range_rules)
        
        self.assertEqual(result['result']['score']['status'], 'PASS')

if __name__ == '__main__':
    unittest.main()