#!/usr/bin/env python3
"""
Comprehensive validation for Daily Dialog dataset
Demonstrates AI agent conversation data validation
"""
# src/ai_data_validator/examples/daily_dialog_validation.py
import sys
import os
import logging
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ai_data_validator.utils.daily_dialog_loader import DailyDialogLoader
from ai_data_validator.validators.completeness import CompletenessValidator
from ai_data_validator.validators.format import FormatValidator
from ai_data_validator.validators.consistency import ConsistencyValidator
from ai_data_validator.validators.quality import QualityValidator
from ai_data_validator.validators.dialog_validator import DialogValidator
from ai_data_validator.core.reporter import ValidationReporter

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_daily_dialog_validation():
    """Run comprehensive validation on Daily Dialog dataset"""
    print("🔍 Daily Dialog Dataset Validation")
    print("=" * 60)
    
    # Initialize components
    loader = DailyDialogLoader()
    reporter = ValidationReporter()
    
    # Load dataset
    logger.info("Loading Daily Dialog dataset...")
    try:
        dataset = loader.load_dataset('train')
        df = loader.convert_to_dataframe(dataset)
        
        print(f"📊 Dataset Overview:")
        print(f"   • Conversations: {df['conversation_id'].nunique()}")
        print(f"   • Total turns: {len(df)}")
        print(f"   • Avg turns per conversation: {len(df) / df['conversation_id'].nunique():.1f}")
        print(f"   • Columns: {list(df.columns)}")
        print()
        
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        print("❌ Could not load dataset. Please check:")
        print("   - Internet connection")
        print("   - Dataset name: anezatra/daily-dialog")
        print("   - HuggingFace hub accessibility")
        return
    
    # Initialize validators
    completeness = CompletenessValidator()
    format_validator = FormatValidator()
    consistency = ConsistencyValidator()
    quality = QualityValidator()
    dialog = DialogValidator()
    
    logger.info("Starting validation checks...")
    
    # 1. COMPLETENESS CHECKS
    print("📋 Running Completeness Checks...")
    reporter.add_report(completeness.check_required_columns(df, [
        'conversation_id', 'turn_number', 'text'
    ]))
    reporter.add_report(completeness.check_missing_values(df))
    reporter.add_report(completeness.check_empty_records(df))
    
    # 2. FORMAT CHECKS
    print("🔤 Running Format Checks...")
    reporter.add_report(format_validator.check_data_types(df, {
        'conversation_id': 'int64',
        'turn_number': 'int64', 
        'text': 'text',
        'emotion': 'numeric',
        'act': 'numeric',
        'text_length': 'numeric'
    }))
    
    # 3. CONSISTENCY CHECKS  
    print("🔄 Running Consistency Checks...")
    
    # Emotion validation (0-6)
    reporter.add_report(consistency.check_categorical_values(df, {
        'emotion': [0, 1, 2, 3, 4, 5, 6]
    }))
    
    # Act validation (1-4)
    reporter.add_report(consistency.check_categorical_values(df, {
        'act': [1, 2, 3, 4]
    }))
    
    # Value ranges
    reporter.add_report(consistency.check_value_ranges(df, {
        'text_length': {'min': 0, 'max': 500},  # Reasonable turn length
        'turn_number': {'min': 0, 'max': 50}    # Reasonable turns per conversation
    }))
    
    # 4. DIALOG-SPECIFIC CHECKS
    print("💬 Running Dialog-Specific Checks...")
    
    # Extract original conversation structure for dialog validations
    conversations = []
    emotions = []
    acts = []
    
    # Reconstruct conversations from dataframe
    for conv_id in df['conversation_id'].unique():
        conv_data = df[df['conversation_id'] == conv_id]
        conversations.append(conv_data['text'].tolist())
        emotions.append(conv_data['emotion'].tolist())
        acts.append(conv_data['act'].tolist())
    
    reporter.add_report(dialog.check_conversation_integrity(conversations))
    reporter.add_report(dialog.check_emotion_consistency(emotions))
    reporter.add_report(dialog.check_act_consistency(acts))
    reporter.add_report(dialog.check_speaker_alternation(conversations))
    
    # 5. QUALITY CHECKS
    print("📈 Running Quality Checks...")
    reporter.add_report(quality.check_class_balance(df, 'emotion'))
    reporter.add_report(quality.check_class_balance(df, 'act'))
    reporter.add_report(quality.check_outliers(df, method='iqr'))
    
    # Generate reports
    print("\n" + "=" * 60)
    print("📊 VALIDATION RESULTS")
    print("=" * 60)
    
    summary = reporter.generate_summary_report()
    print(summary)
    
    # Export reports
    os.makedirs('reports', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    reporter.export_to_json(f'reports/daily_dialog_validation_{timestamp}.json')
    reporter.export_to_html(f'reports/daily_dialog_validation_{timestamp}.html')
    
    print(f"\n💾 Reports saved to:")
    print(f"   • reports/daily_dialog_validation_{timestamp}.json")
    print(f"   • reports/daily_dialog_validation_{timestamp}.html")
    
    # Show key findings
    print("\n🔍 Key Findings:")
    show_key_findings(reporter, loader)

def show_key_findings(reporter, loader):
    """Display important validation findings"""
    emotion_map = loader.get_emotion_mapping()
    act_map = loader.get_act_mapping()
    
    for report in reporter.reports:
        if report['check_name'] == 'emotion_consistency':
            emotion_dist = report['result'].get('emotion_distribution', {})
            print(f"   • Emotion Distribution:")
            for code, count in sorted(emotion_dist.items()):
                try:
                    # Safely convert code to integer
                    code_int = int(str(code).strip()) if str(code).strip() else 4
                    emotion_name = emotion_map.get(code_int, f"unknown({code})")
                    print(f"     {emotion_name}: {count} turns")
                except (ValueError, TypeError):
                    print(f"     invalid emotion code '{code}': {count} turns")
        
        elif report['check_name'] == 'act_consistency':
            act_dist = report['result'].get('act_distribution', {})
            print(f"   • Dialogue Act Distribution:")
            for code, count in sorted(act_dist.items()):
                try:
                    # Safely convert code to integer
                    code_int = int(str(code).strip()) if str(code).strip() else 1
                    act_name = act_map.get(code_int, f"unknown({code})")
                    print(f"     {act_name}: {count} turns")
                except (ValueError, TypeError):
                    print(f"     invalid act code '{code}': {count} turns")
        
        elif report['check_name'] == 'conversation_integrity':
            stats = report['result']
            print(f"   • Conversation Stats:")
            print(f"     Avg turns per conversation: {stats.get('avg_conversation_length', 0):.1f}")
            print(f"     Avg words per turn: {stats.get('avg_turn_length', 0):.1f}")
            print(f"     Empty conversations: {stats.get('empty_conversations', 0)}")

if __name__ == "__main__":
    run_daily_dialog_validation()