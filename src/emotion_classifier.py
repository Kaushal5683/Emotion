"""
Emotion Classification Module using MuRIL Transformer

This module implements the core emotion recognition pipeline using Google's MuRIL
(Multilingual Representations for Indian Languages) model, specifically optimized
for Hindi/Hinglish sentiment analysis.
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline,
    TrainingArguments,
    Trainer
)
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class HindiEmotionClassifier:
    """
    Advanced emotion classifier for Hindi/Hinglish lyrics using MuRIL transformer.
    Supports both pre-trained models and fine-tuning capabilities.
    """
    
    def __init__(self, model_name: str = "google/muril-base-cased", 
                 custom_model_path: Optional[str] = None,
                 device: Optional[str] = None):
        """
        Initialize the emotion classifier.
        
        Args:
            model_name: HuggingFace model identifier
            custom_model_path: Path to custom fine-tuned model
            device: Device to run inference on ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.custom_model_path = custom_model_path
        
        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        
        # Emotion labels mapping
        self.emotion_labels = {
            0: "sad",      # उदास
            1: "happy",    # खुश  
            2: "romantic", # रोमांटिक
            3: "angry",    # गुस्सा
            4: "peaceful", # शांत
            5: "energetic" # उत्साहित
        }
        
        # Initialize model and tokenizer
        self.tokenizer = None
        self.model = None
        self.classifier_pipeline = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            if self.custom_model_path and Path(self.custom_model_path).exists():
                # Load custom fine-tuned model
                logger.info(f"Loading custom model from: {self.custom_model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.custom_model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.custom_model_path
                )
            else:
                # Load pre-trained model and adapt for sentiment analysis
                logger.info(f"Loading pre-trained model: {self.model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                
                # For demonstration, we'll use a Hindi sentiment model
                # In practice, you'd fine-tune MuRIL on your specific emotion dataset
                sentiment_model = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
                
                try:
                    self.classifier_pipeline = pipeline(
                        "sentiment-analysis",
                        model=sentiment_model,
                        tokenizer=sentiment_model,
                        device=0 if self.device == "cuda" else -1
                    )
                    logger.info("Loaded multilingual sentiment model as fallback")
                except Exception as e:
                    logger.warning(f"Failed to load sentiment model: {e}")
                    # Fallback to basic MuRIL
                    self.model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_name,
                        num_labels=len(self.emotion_labels)
                    )
            
            if self.model:
                self.model.to(self.device)
                self.model.eval()
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict_emotion(self, text: str, return_probabilities: bool = False) -> Dict:
        """
        Predict emotion for given text.
        
        Args:
            text: Input text (lyrics)
            return_probabilities: Whether to return probability scores
            
        Returns:
            Dictionary with emotion prediction and optional probabilities
        """
        if not text or not text.strip():
            return {"emotion": "neutral", "confidence": 0.0}
        
        try:
            if self.classifier_pipeline:
                # Use the pipeline for inference
                result = self.classifier_pipeline(text)
                
                # Map sentiment to emotion categories
                emotion_mapping = {
                    "POSITIVE": "happy",
                    "NEGATIVE": "sad", 
                    "NEUTRAL": "peaceful"
                }
                
                predicted_sentiment = result[0]['label']
                confidence = result[0]['score']
                emotion = emotion_mapping.get(predicted_sentiment, "peaceful")
                
                response = {
                    "emotion": emotion,
                    "confidence": confidence,
                    "raw_prediction": result[0]
                }
                
                if return_probabilities:
                    response["probabilities"] = {emotion: confidence}
                
                return response
            
            elif self.model and self.tokenizer:
                # Use custom model for inference
                return self._predict_with_custom_model(text, return_probabilities)
            
            else:
                raise ValueError("No model available for prediction")
                
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return {"emotion": "unknown", "confidence": 0.0, "error": str(e)}
    
    def _predict_with_custom_model(self, text: str, return_probabilities: bool = False) -> Dict:
        """Predict using custom fine-tuned model."""
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        ).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][predicted_class].item()
        
        emotion = self.emotion_labels.get(predicted_class, "unknown")
        
        response = {
            "emotion": emotion,
            "confidence": confidence
        }
        
        if return_probabilities:
            probs_dict = {}
            for idx, label in self.emotion_labels.items():
                probs_dict[label] = probabilities[0][idx].item()
            response["probabilities"] = probs_dict
        
        return response
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict emotions for a batch of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for text in texts:
            result = self.predict_emotion(text)
            results.append(result)
        return results
    
    def get_emotion_distribution(self, text: str) -> Dict[str, float]:
        """
        Get probability distribution over all emotion categories.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary mapping emotions to probabilities
        """
        result = self.predict_emotion(text, return_probabilities=True)
        return result.get("probabilities", {})
    
    def analyze_lyrics_structure(self, lyrics: str) -> Dict:
        """
        Analyze emotion progression through different parts of lyrics.
        
        Args:
            lyrics: Full lyrics text
            
        Returns:
            Analysis of emotional progression
        """
        # Split lyrics into verses/sections
        sections = self._split_into_sections(lyrics)
        
        section_emotions = []
        for i, section in enumerate(sections):
            if section.strip():
                emotion_result = self.predict_emotion(section, return_probabilities=True)
                section_emotions.append({
                    "section": i + 1,
                    "text_preview": section[:100] + "..." if len(section) > 100 else section,
                    "emotion": emotion_result["emotion"],
                    "confidence": emotion_result["confidence"],
                    "probabilities": emotion_result.get("probabilities", {})
                })
        
        # Overall emotion (full lyrics)
        overall_emotion = self.predict_emotion(lyrics, return_probabilities=True)
        
        return {
            "overall_emotion": overall_emotion,
            "section_analysis": section_emotions,
            "emotional_progression": [s["emotion"] for s in section_emotions],
            "average_confidence": np.mean([s["confidence"] for s in section_emotions])
        }
    
    def _split_into_sections(self, lyrics: str) -> List[str]:
        """Split lyrics into meaningful sections for analysis."""
        # Split by double newlines (paragraph breaks)
        sections = lyrics.split('\n\n')
        
        # If no paragraph breaks, split by single newlines and group
        if len(sections) == 1:
            lines = lyrics.split('\n')
            sections = []
            current_section = []
            
            for line in lines:
                current_section.append(line)
                # Group every 4 lines as a section
                if len(current_section) >= 4:
                    sections.append('\n'.join(current_section))
                    current_section = []
            
            # Add remaining lines
            if current_section:
                sections.append('\n'.join(current_section))
        
        return [s.strip() for s in sections if s.strip()]
    
    def save_model(self, save_path: str):
        """Save the current model and tokenizer."""
        if self.model and self.tokenizer:
            Path(save_path).mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            
            # Save emotion labels mapping
            with open(Path(save_path) / "emotion_labels.json", "w") as f:
                json.dump(self.emotion_labels, f, indent=2)
            
            logger.info(f"Model saved to: {save_path}")
        else:
            logger.error("No model to save")
    
    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        return {
            "model_name": self.model_name,
            "custom_model_path": self.custom_model_path,
            "device": self.device,
            "emotion_labels": self.emotion_labels,
            "has_custom_model": self.model is not None,
            "has_pipeline": self.classifier_pipeline is not None
        }


class EmotionDatasetProcessor:
    """
    Utility class for processing emotion datasets for fine-tuning.
    """
    
    @staticmethod
    def prepare_dataset(lyrics_file: str, emotions_file: str) -> List[Dict]:
        """
        Prepare dataset for training from lyrics and emotion label files.
        
        Args:
            lyrics_file: Path to file containing lyrics
            emotions_file: Path to file containing emotion labels
            
        Returns:
            List of training examples
        """
        # This would be implemented based on your specific dataset format
        # For now, return empty list as placeholder
        return []
    
    @staticmethod
    def create_bollywood_dataset() -> List[Dict]:
        """
        Create a sample dataset with common Bollywood song emotions.
        This is for demonstration - in practice you'd use a real dataset.
        """
        sample_data = [
            {
                "text": "Tum hi ho, tum hi ho, jo vaada kiya nibhaana padega",
                "label": "romantic"
            },
            {
                "text": "Khushi ke pal kahan gaye, udaasi ne gher liya",
                "label": "sad"
            },
            {
                "text": "Nach le, nach le, saara jahan nach le",
                "label": "energetic"
            },
            {
                "text": "Shanti se baith kar, mann ko sukoon mil gaya",
                "label": "peaceful"
            },
            {
                "text": "Gussa aa raha hai, control nahi ho raha",
                "label": "angry"
            },
            {
                "text": "Haste haste din guzar jaate hain",
                "label": "happy"
            }
        ]
        
        return sample_data


# Example usage and testing
if __name__ == "__main__":
    # Initialize classifier
    classifier = HindiEmotionClassifier()
    
    # Test with sample Hinglish lyrics
    test_lyrics = [
        "Tum hi ho, tum hi ho, jo vaada kiya nibhaana padega",
        "Dil crazy hai, control nahi hota, tere ishq mein pagal ho gaya",
        "Khushi ke pal kahan gaye, udaasi ne gher liya hai",
        "Nach le, nach le, saara jahan nach le",
        "Gussa aa raha hai, kya karu main"
    ]
    
    print("=== Single Predictions ===")
    for lyrics in test_lyrics:
        result = classifier.predict_emotion(lyrics, return_probabilities=True)
        print(f"Lyrics: {lyrics}")
        print(f"Emotion: {result['emotion']} (confidence: {result['confidence']:.3f})")
        print(f"Probabilities: {result.get('probabilities', {})}")
        print("-" * 50)
    
    # Test batch prediction
    print("\n=== Batch Predictions ===")
    batch_results = classifier.predict_batch(test_lyrics)
    for i, result in enumerate(batch_results):
        print(f"Text {i+1}: {result['emotion']} ({result['confidence']:.3f})")
    
    # Test lyrics structure analysis
    print("\n=== Lyrics Structure Analysis ===")
    full_lyrics = """
    Tum hi ho, tum hi ho
    Jo vaada kiya nibhaana padega
    
    Dil mein basi ho tum hi
    Jaan mein rachi ho tum hi
    
    Khushi ho ya gham ho
    Tum hi ho, tum hi ho
    """
    
    analysis = classifier.analyze_lyrics_structure(full_lyrics)
    print(f"Overall emotion: {analysis['overall_emotion']['emotion']}")
    print(f"Emotional progression: {analysis['emotional_progression']}")
    print(f"Average confidence: {analysis['average_confidence']:.3f}")
    
    # Model info
    print(f"\n=== Model Info ===")
    info = classifier.get_model_info()
    for key, value in info.items():
        print(f"{key}: {value}")
