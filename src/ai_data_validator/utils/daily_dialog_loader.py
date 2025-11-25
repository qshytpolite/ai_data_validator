# src/ai_data_validator/utils/daily_dialog_loader.py
from datasets import load_dataset
import pandas as pd
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

class DailyDialogLoader:
    """Loader specifically for Daily Dialog dataset"""
    
    @staticmethod
    def load_dataset(split: str = 'train') -> Dict[str, Any]:
        """
        Load Daily Dialog dataset from Hugging Face
        
        Args:
            split: Dataset split ('train', 'validation', 'test')
            
        Returns:
            Dictionary with loaded data
        """
        try:
            logger.info(f"Loading Daily Dialog {split} dataset...")
            # Use the working dataset you found
            dataset = load_dataset("anezatra/daily-dialog", split=split)
            logger.info(f"Successfully loaded {len(dataset)} conversations")
            return dataset
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    @staticmethod
    def convert_to_dataframe(dataset) -> pd.DataFrame:
        """
        Convert Hugging Face dataset to pandas DataFrame with exploded turns
        
        Returns:
            DataFrame with each row representing a single turn
        """
        all_turns = []
        
        for conv_idx, conversation in enumerate(dataset):
            # Handle different dataset structures
            if 'dialog' in conversation:
                dialog = conversation['dialog']
            elif 'text' in conversation:
                # Some datasets use 'text' instead of 'dialog'
                dialog = conversation['text']
            else:
                logger.warning(f"Conversation {conv_idx} has no dialog/text field")
                continue
            
            # Handle emotion data - safely convert to list and clean
            emotions = []
            if 'emotion' in conversation:
                raw_emotions = conversation['emotion']
                if isinstance(raw_emotions, str):
                    # Convert string to list and clean
                    emotions = [e.strip() for e in raw_emotions.split(',') if e.strip()]
                elif isinstance(raw_emotions, list):
                    emotions = [str(e).strip() for e in raw_emotions if str(e).strip()]
            else:
                # Create default emotions if not present
                emotions = ['4'] * len(dialog)  # Default to happiness
            
            # Handle act data
            acts = []
            if 'act' in conversation:
                raw_acts = conversation['act']
                if isinstance(raw_acts, str):
                    acts = [a.strip() for a in raw_acts.split(',') if a.strip()]
                elif isinstance(raw_acts, list):
                    acts = [str(a).strip() for a in raw_acts if str(a).strip()]
            else:
                # Create default acts if not present
                acts = ['1'] * len(dialog)  # Default to inform
            
            for turn_idx, turn_text in enumerate(dialog):
                # Safely get emotion and act values
                emotion_val = emotions[turn_idx] if turn_idx < len(emotions) else '4'
                act_val = acts[turn_idx] if turn_idx < len(acts) else '1'
                
                # Clean and convert values
                try:
                    emotion_int = int(emotion_val) if emotion_val.strip() else 4
                except (ValueError, AttributeError):
                    emotion_int = 4  # Default to happiness on error
                
                try:
                    act_int = int(act_val) if act_val.strip() else 1
                except (ValueError, AttributeError):
                    act_int = 1  # Default to inform on error
                
                turn_data = {
                    'conversation_id': conv_idx,
                    'turn_number': turn_idx,
                    'text': turn_text,
                    'emotion': emotion_int,
                    'act': act_int,
                    'text_length': len(str(turn_text).split()),
                    'has_text': bool(turn_text and str(turn_text).strip())
                }
                all_turns.append(turn_data)
        
        df = pd.DataFrame(all_turns)
        logger.info(f"Created DataFrame with {len(df)} turns from {len(dataset)} conversations")
        return df
    
    @staticmethod
    def get_emotion_mapping() -> Dict[int, str]:
        """Return emotion code to label mapping"""
        return {
            0: "no emotion",
            1: "anger", 
            2: "disgust",
            3: "fear",
            4: "happiness",
            5: "sadness",
            6: "surprise"
        }
    
    @staticmethod
    def get_act_mapping() -> Dict[int, str]:
        """Return dialogue act code to label mapping"""
        return {
            1: "inform",
            2: "question",
            3: "directive",
            4: "commissive"
        }