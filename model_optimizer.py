"""
Model Optimization Module for Hindi Emotion Recognition

Implements ONNX conversion and quantization techniques to optimize
transformer models for fast inference while maintaining accuracy.
"""

import torch
import onnx
import onnxruntime as ort
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from optimum.onnxruntime import ORTModelForSequenceClassification, ORTOptimizer, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig, AutoOptimizationConfig
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple
import time

logger = logging.getLogger(__name__)


class ModelOptimizer:
    """
    Optimizes transformer models for fast inference using ONNX and quantization.
    """
    
    def __init__(self, model_name: str = "google/muril-base-cased"):
        self.model_name = model_name
        self.tokenizer = None
        self.original_model = None
        self.optimized_model = None
        self.ort_session = None
        
    def optimize_model(self, 
                      output_dir: str,
                      quantization: bool = True,
                      optimization_level: str = "O2") -> str:
        """
        Complete optimization pipeline: ONNX conversion + quantization.
        
        Args:
            output_dir: Directory to save optimized model
            quantization: Whether to apply quantization
            optimization_level: ONNX optimization level (O1, O2, O3)
            
        Returns:
            Path to optimized model
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting model optimization for: {self.model_name}")
        
        # Step 1: Load original model
        self._load_original_model()
        
        # Step 2: Convert to ONNX
        onnx_path = self._convert_to_onnx(output_path)
        
        # Step 3: Apply optimizations
        optimized_path = self._apply_optimizations(onnx_path, optimization_level)
        
        # Step 4: Apply quantization if requested
        if quantization:
            quantized_path = self._apply_quantization(optimized_path)
            final_path = quantized_path
        else:
            final_path = optimized_path
        
        # Step 5: Create optimized runtime session
        self._create_ort_session(final_path)
        
        # Step 6: Benchmark performance
        self._benchmark_model(final_path)
        
        logger.info(f"Model optimization completed. Saved to: {final_path}")
        return str(final_path)
    
    def _load_original_model(self):
        """Load the original transformer model and tokenizer."""
        logger.info("Loading original model...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # For sentiment analysis, we'll use a multilingual model
        # In practice, you'd use your fine-tuned model
        try:
            self.original_model = AutoModelForSequenceClassification.from_pretrained(
                "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
            )
        except Exception as e:
            logger.warning(f"Failed to load sentiment model, using base model: {e}")
            self.original_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=6  # Our emotion categories
            )
        
        self.original_model.eval()
    
    def _convert_to_onnx(self, output_path: Path) -> Path:
        """Convert PyTorch model to ONNX format."""
        logger.info("Converting to ONNX format...")
        
        onnx_path = output_path / "model.onnx"
        
        # Create dummy input for tracing
        dummy_input = self.tokenizer(
            "Sample text for conversion",
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Export to ONNX
        torch.onnx.export(
            self.original_model,
            tuple(dummy_input.values()),
            str(onnx_path),
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence'},
                'attention_mask': {0: 'batch_size', 1: 'sequence'},
                'logits': {0: 'batch_size'}
            },
            opset_version=14,
            do_constant_folding=True
        )
        
        # Verify ONNX model
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        
        logger.info(f"ONNX model saved to: {onnx_path}")
        return onnx_path
    
    def _apply_optimizations(self, onnx_path: Path, optimization_level: str) -> Path:
        """Apply ONNX runtime optimizations."""
        logger.info(f"Applying optimizations (level: {optimization_level})...")
        
        optimized_path = onnx_path.parent / "model_optimized.onnx"
        
        # Create optimization configuration
        optimization_config = AutoOptimizationConfig.with_optimization_level(
            optimization_level=optimization_level
        )
        
        # Apply optimizations
        optimizer = ORTOptimizer.from_pretrained(onnx_path.parent)
        optimizer.optimize(
            save_dir=str(optimized_path.parent),
            optimization_config=optimization_config,
            file_suffix="_optimized"
        )
        
        return optimized_path
    
    def _apply_quantization(self, model_path: Path) -> Path:
        """Apply INT8 quantization for faster inference."""
        logger.info("Applying INT8 quantization...")
        
        quantized_path = model_path.parent / "model_quantized.onnx"
        
        # Create quantization configuration
        quantization_config = AutoQuantizationConfig.with_optimization_level(
            optimization_level="O2",
            per_channel=True,
            reduce_range=True,
            operators_to_quantize=['MatMul', 'Add', 'Mul']
        )
        
        # Apply quantization
        quantizer = ORTQuantizer.from_pretrained(model_path.parent)
        quantizer.quantize(
            save_dir=str(quantized_path.parent),
            quantization_config=quantization_config,
            file_suffix="_quantized"
        )
        
        return quantized_path
    
    def _create_ort_session(self, model_path: Path):
        """Create ONNX Runtime session for inference."""
        logger.info("Creating ONNX Runtime session...")
        
        # Configure session options for optimal performance
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 4
        session_options.inter_op_num_threads = 4
        
        # Use GPU if available
        providers = ['CPUExecutionProvider']
        if ort.get_device() == 'GPU':
            providers.insert(0, 'CUDAExecutionProvider')
        
        self.ort_session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=providers
        )
        
        logger.info(f"ONNX Runtime session created with providers: {providers}")
    
    def _benchmark_model(self, model_path: Path):
        """Benchmark the optimized model performance."""
        logger.info("Benchmarking model performance...")
        
        # Test texts
        test_texts = [
            "Tum hi ho, tum hi ho",
            "Dil crazy hai, control nahi hota",
            "Khushi ke pal kahan gaye",
            "Nach le, nach le, saara jahan nach le"
        ]
        
        # Warm up
        for _ in range(5):
            self.predict_optimized(test_texts[0])
        
        # Benchmark
        total_time = 0
        num_runs = 50
        
        for text in test_texts:
            start_time = time.time()
            for _ in range(num_runs):
                self.predict_optimized(text)
            end_time = time.time()
            
            avg_time = (end_time - start_time) / num_runs * 1000  # ms
            total_time += avg_time
            logger.info(f"Average inference time for '{text[:30]}...': {avg_time:.2f}ms")
        
        overall_avg = total_time / len(test_texts)
        logger.info(f"Overall average inference time: {overall_avg:.2f}ms")
    
    def predict_optimized(self, text: str) -> Dict:
        """
        Predict using the optimized ONNX model.
        
        Args:
            text: Input text
            
        Returns:
            Prediction results
        """
        if not self.ort_session:
            raise ValueError("Optimized model not loaded. Run optimize_model() first.")
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Run inference
        ort_inputs = {
            'input_ids': inputs['input_ids'].astype(np.int64),
            'attention_mask': inputs['attention_mask'].astype(np.int64)
        }
        
        outputs = self.ort_session.run(None, ort_inputs)
        logits = outputs[0]
        
        # Apply softmax and get prediction
        probabilities = self._softmax(logits[0])
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        # Map to emotion labels (simplified mapping)
        emotion_labels = {
            0: "negative",
            1: "neutral", 
            2: "positive"
        }
        
        # Enhanced emotion mapping based on confidence and text analysis
        emotion = self._map_to_detailed_emotion(text, predicted_class, confidence)
        
        return {
            "emotion": emotion,
            "confidence": float(confidence),
            "raw_prediction": int(predicted_class),
            "probabilities": {
                "negative": float(probabilities[0]) if len(probabilities) > 0 else 0.0,
                "neutral": float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                "positive": float(probabilities[2]) if len(probabilities) > 2 else 0.0
            }
        }
    
    def _softmax(self, x):
        """Apply softmax function."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def _map_to_detailed_emotion(self, text: str, predicted_class: int, confidence: float) -> str:
        """
        Map basic sentiment to detailed emotions using text analysis.
        """
        text_lower = text.lower()
        
        # Keywords for different emotions
        emotion_keywords = {
            "romantic": ["love", "pyaar", "ishq", "dil", "heart", "mohabbat", "tum", "tu"],
            "sad": ["udaas", "gham", "dukh", "rona", "cry", "tears", "lonely", "khali"],
            "happy": ["khushi", "happy", "smile", "hasna", "celebrate", "party", "joy"],
            "energetic": ["dance", "nach", "energy", "josh", "power", "strong", "fast"],
            "angry": ["gussa", "angry", "mad", "fight", "ladna", "hate", "nafrat"],
            "peaceful": ["shanti", "peace", "calm", "sukoon", "quiet", "meditation"]
        }
        
        # Count keyword matches
        emotion_scores = {}
        for emotion, keywords in emotion_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            emotion_scores[emotion] = score
        
        # Get the emotion with highest keyword score
        best_emotion = max(emotion_scores, key=emotion_scores.get)
        
        # If no keywords found, use basic sentiment mapping
        if emotion_scores[best_emotion] == 0:
            if predicted_class == 0:  # negative
                return "sad"
            elif predicted_class == 2:  # positive
                return "happy"
            else:  # neutral
                return "peaceful"
        
        return best_emotion
    
    def get_model_info(self) -> Dict:
        """Get information about the optimized model."""
        info = {
            "original_model": self.model_name,
            "has_ort_session": self.ort_session is not None,
            "ort_providers": self.ort_session.get_providers() if self.ort_session else None
        }
        
        if self.ort_session:
            # Get model metadata
            model_meta = self.ort_session.get_modelmeta()
            info.update({
                "model_version": model_meta.version,
                "producer_name": model_meta.producer_name,
                "graph_name": model_meta.graph_name
            })
        
        return info


class OptimizedEmotionClassifier:
    """
    High-level interface for the optimized emotion classifier.
    """
    
    def __init__(self, optimized_model_path: str):
        self.optimizer = ModelOptimizer()
        self.optimizer._create_ort_session(Path(optimized_model_path))
        self.optimizer.tokenizer = AutoTokenizer.from_pretrained("google/muril-base-cased")
    
    def predict(self, text: str) -> Dict:
        """Predict emotion for text using optimized model."""
        return self.optimizer.predict_optimized(text)
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict emotions for batch of texts."""
        return [self.predict(text) for text in texts]


# Example usage and testing
if __name__ == "__main__":
    # Initialize optimizer
    optimizer = ModelOptimizer()
    
    # Optimize model
    try:
        optimized_path = optimizer.optimize_model(
            output_dir="./optimized_models",
            quantization=True,
            optimization_level="O2"
        )
        
        # Test optimized model
        test_texts = [
            "Tum hi ho, tum hi ho, jo vaada kiya nibhaana padega",
            "Dil crazy hai, control nahi hota",
            "Khushi ke pal kahan gaye, udaasi ne gher liya",
            "Nach le, nach le, saara jahan nach le"
        ]
        
        print("=== Optimized Model Predictions ===")
        for text in test_texts:
            result = optimizer.predict_optimized(text)
            print(f"Text: {text}")
            print(f"Emotion: {result['emotion']} (confidence: {result['confidence']:.3f})")
            print(f"Probabilities: {result['probabilities']}")
            print("-" * 50)
        
        # Model info
        print("\n=== Model Info ===")
        info = optimizer.get_model_info()
        for key, value in info.items():
            print(f"{key}: {value}")
            
    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        print(f"Error: {e}")
        print("Note: This requires additional dependencies. Install with:")
        print("pip install optimum[onnxruntime] onnx onnxruntime")
