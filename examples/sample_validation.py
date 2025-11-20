#!/usr/bin/env python3
"""
Sample script demonstrating the data validation framework
for AI agent training datasets
"""
# examples/sample_validation.py
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ai_data_validator.validators.completeness import CompletenessValidator
from ai_data_validator.validators.format import FormatValidator
from ai_data_validator.validators.consistency import ConsistencyValidator
from ai_data_validator.validators.quality import QualityValidator
from ai_data_validator.core.reporter import ValidationReporter
from ai_data_validator.utils.data_loader import DataLoader

def create_sample_ai_dataset():
    """Create a sample dataset simulating AI training data"""
    np.random.seed(42)
    
    n_samples = 1000
    
    data = {
        'user_id': range(1, n_samples + 1),
        'conversation_id': np.random.randint(1, 100, n_samples),
        'timestamp': pd.date_range('2023-01-01', periods=n_samples, freq='H'),
        'user_message': [f"Sample message {i}" for i in range(n_samples)],
        'agent_response': [f"Sample response {i}" for i in range(n_samples)],
        'response_length': np.random.randint(10, 500, n_samples),
        'sentiment_score': np.random.normal(0, 1, n_samples),
        'intent_category': np.random.choice(['greeting', 'question', 'complaint', 'feedback', 'unknown'], n_samples),
        'success_flag': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
        'processing_time': np.random.exponential(2, n_samples)
    }
    
    # Introduce some data quality issues
    df = pd.DataFrame(data)
    
    # Add missing values
    df.loc[10:20, 'user_message'] = None
    df.loc[50:60, 'sentiment_score'] = np.nan
    
    # Add format issues - convert user_id to object first to allow mixed types
    df['user_id'] = df['user_id'].astype(object)
    df.loc[100:110, 'user_id'] = 'invalid'
    
    # Add outliers
    df.loc[200, 'processing_time'] = 1000  # Extreme outlier
    df.loc[201:205, 'response_length'] = -1  # Invalid values
    
    # Add inconsistent categorical values
    df.loc[300:305, 'intent_category'] = 'invalid_category'
    
    return df

def main():
    """Run comprehensive validation on sample AI dataset"""
    print("AI Data Validation Framework Demo")
    print("=" * 50)
    
    # Create sample dataset
    print("Creating sample AI training dataset...")
    df = create_sample_ai_dataset()
    print(f"Dataset shape: {df.shape}")
    
    # Initialize validators and reporter
    completeness_validator = CompletenessValidator()
    format_validator = FormatValidator()
    consistency_validator = ConsistencyValidator()
    quality_validator = QualityValidator()
    reporter = ValidationReporter()
    
    # Define validation rules
    required_columns = ['user_id', 'conversation_id', 'timestamp', 'user_message', 'agent_response']
    expected_types = {
        'user_id': 'int64',
        'conversation_id': 'int64',
        'timestamp': 'datetime64[ns]',
        'user_message': 'text',
        'agent_response': 'text',
        'response_length': 'numeric',
        'sentiment_score': 'numeric',
        'intent_category': 'categorical',
        'success_flag': 'numeric',
        'processing_time': 'numeric'
    }
    
    range_rules = {
        'response_length': {'min': 1, 'max': 1000},
        'sentiment_score': {'min': -5, 'max': 5},
        'processing_time': {'min': 0, 'max': 60}
    }
    
    allowed_categories = {
        'intent_category': ['greeting', 'question', 'complaint', 'feedback', 'unknown']
    }
    
    # Run completeness validations
    print("\nRunning completeness validations...")
    reporter.add_report(completeness_validator.check_required_columns(df, required_columns))
    reporter.add_report(completeness_validator.check_missing_values(df))
    reporter.add_report(completeness_validator.check_empty_records(df))
    
    # Run format validations
    print("Running format validations...")
    reporter.add_report(format_validator.check_data_types(df, expected_types))
    
    # Run consistency validations
    print("Running consistency validations...")
    reporter.add_report(consistency_validator.check_value_ranges(df, range_rules))
    reporter.add_report(consistency_validator.check_categorical_values(df, allowed_categories))
    
    # Run quality validations
    print("Running quality validations...")
    reporter.add_report(quality_validator.check_class_balance(df, 'intent_category'))
    reporter.add_report(quality_validator.check_feature_correlation(df))
    reporter.add_report(quality_validator.check_outliers(df))
    
    # Generate reports
    print("\n" + "=" * 50)
    print("VALIDATION RESULTS")
    print("=" * 50)
    
    print(reporter.generate_summary_report())
    
    # Export reports
    os.makedirs('reports', exist_ok=True)
    reporter.export_to_json('reports/validation_report.json')
    reporter.export_to_html('reports/validation_report.html')
    
    print(f"\nDetailed reports saved to 'reports/' directory")
    
    # Show sample of failed checks
    print("\nCritical Issues Found:")
    for report in reporter.reports:
        if report['result'].get('status') == 'FAIL':
            check_name = report['check_name']
            result = report['result']
            print(f"- {check_name}: {result.get('message', 'Check failed')}")

if __name__ == "__main__":
    main()