# src/ai_data_validator/validators/dialog_validator.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from ..core.validator import BaseValidator

class DialogValidator(BaseValidator):
    """Specialized validator for dialogue datasets"""
    
    def __init__(self):
        super().__init__("dialog")

    # Add the main validation method
    def validate(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Main validation method - runs all dialog validations
        """
        conversations = kwargs.get('conversations', [])
        emotions = kwargs.get('emotions', [])
        acts = kwargs.get('acts', [])
        
        results = {}
        
        if conversations:
            results['conversation_integrity'] = self.check_conversation_integrity(conversations)
        
        if emotions:
            results['emotion_consistency'] = self.check_emotion_consistency(emotions)
        
        if acts:
            results['act_consistency'] = self.check_act_consistency(acts)
        
        if conversations:
            results['speaker_alternation'] = self.check_speaker_alternation(conversations)
        
        return self._format_result("comprehensive_dialog_validation", results)
    
    def check_conversation_integrity(self, conversations: List[List[str]]) -> Dict[str, Any]:
        """Validate conversation structure and flow"""
        results = {
            "total_conversations": len(conversations),
            "empty_conversations": 0,
            "short_conversations": 0,
            "turn_statistics": [],
            "issues": []
        }
        
        for i, conv in enumerate(conversations):
            # Check for empty conversations
            if len(conv) == 0:
                results["empty_conversations"] += 1
                results["issues"].append(f"Conversation {i} is empty")
                continue
            
            # Check for very short conversations
            if len(conv) < 2:
                results["short_conversations"] += 1
                results["issues"].append(f"Conversation {i} has only {len(conv)} turns")
            
            # Analyze turn lengths
            turn_lengths = [len(turn.split()) for turn in conv if turn.strip()]
            results["turn_statistics"].append({
                "conversation_id": i,
                "turns": len(conv),
                "avg_turn_length": np.mean(turn_lengths) if turn_lengths else 0,
                "min_turn_length": min(turn_lengths) if turn_lengths else 0,
                "max_turn_length": max(turn_lengths) if turn_lengths else 0
            })
        
        # Calculate overall statistics
        if results["turn_statistics"]:
            stats_df = pd.DataFrame(results["turn_statistics"])
            results["avg_conversation_length"] = stats_df["turns"].mean()
            results["avg_turn_length"] = stats_df["avg_turn_length"].mean()
        else:
            results["avg_conversation_length"] = 0
            results["avg_turn_length"] = 0
        
        results["status"] = "PASS" if results["empty_conversations"] == 0 else "FAIL"
        
        return self._format_result("conversation_integrity", results)
    
    def check_emotion_consistency(self, emotions: List[List[int]]) -> Dict[str, Any]:
        """Validate emotion label consistency"""
        valid_emotions = {0, 1, 2, 3, 4, 5, 6}  # Daily Dialog emotion codes
        all_emotion_values = []
        invalid_emotions = []
        
        for conv_idx, conv_emotions in enumerate(emotions):
            for turn_idx, emotion in enumerate(conv_emotions):
                all_emotion_values.append(emotion)
                if emotion not in valid_emotions:
                    invalid_emotions.append({
                        "conversation": conv_idx,
                        "turn": turn_idx,
                        "invalid_emotion": emotion
                    })
        
        emotion_counts = pd.Series(all_emotion_values).value_counts().to_dict()
        
        result = {
            "total_emotion_annotations": len(all_emotion_values),
            "invalid_emotion_count": len(invalid_emotions),
            "invalid_emotions": invalid_emotions[:10],  # Limit output
            "emotion_distribution": emotion_counts,
            "valid_emotion_range": list(valid_emotions),
            "status": "PASS" if len(invalid_emotions) == 0 else "FAIL"
        }
        
        return self._format_result("emotion_consistency", result)
    
    def check_act_consistency(self, acts: List[List[int]]) -> Dict[str, Any]:
        """Validate dialogue act consistency"""
        valid_acts = {1, 2, 3, 4}  # Daily Dialog act codes
        all_act_values = []
        invalid_acts = []
        
        for conv_idx, conv_acts in enumerate(acts):
            for turn_idx, act in enumerate(conv_acts):
                all_act_values.append(act)
                if act not in valid_acts:
                    invalid_acts.append({
                        "conversation": conv_idx,
                        "turn": turn_idx,
                        "invalid_act": act
                    })
        
        act_counts = pd.Series(all_act_values).value_counts().to_dict()
        
        result = {
            "total_act_annotations": len(all_act_values),
            "invalid_act_count": len(invalid_acts),
            "invalid_acts": invalid_acts[:10],  # Limit output
            "act_distribution": act_counts,
            "valid_act_range": list(valid_acts),
            "status": "PASS" if len(invalid_acts) == 0 else "FAIL"
        }
        
        return self._format_result("act_consistency", result)
    
    def check_speaker_alternation(self, conversations: List[List[str]]) -> Dict[str, Any]:
        """Check if conversations show proper speaker alternation patterns"""
        issues = []
        
        for conv_idx, conversation in enumerate(conversations):
            if len(conversation) < 2:
                continue
                
            # Simple check: very short turns might indicate missing speaker changes
            for turn_idx, turn in enumerate(conversation):
                words = turn.split()
                if len(words) < 2:  # Very short turn
                    issues.append({
                        "conversation": conv_idx,
                        "turn": turn_idx,
                        "issue": "Very short turn (potential missing context)",
                        "word_count": len(words)
                    })
        
        result = {
            "total_conversations_checked": len(conversations),
            "alternation_issues": len(issues),
            "detailed_issues": issues[:10],  # Limit output
            "status": "PASS" if len(issues) < len(conversations) * 0.1 else "WARNING"  # <10% issues
        }
        
        return self._format_result("speaker_alternation", result)