"""
Main Hindi Emotion Recognizer Module

Integrates all components to provide a unified interface for Hindi music emotion recognition.
Implements the "High-Speed Path" approach with lyrics-first analysis.
"""

import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import time

from lyric_acquisition import LyricAcquisition
from text_preprocessing import HindiTextPreprocessor
from emotion_classifier import HindiEmotionClassifier
from model_optimizer import OptimizedEmotionClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HindiEmotionRecognizer:
    """
    Main class for Hindi music emotion recognition.
    
    Implements the complete pipeline:
    1. Lyric acquisition with fallback methods
    2. Text preprocessing for Hinglish
    3. Emotion classification using optimized transformer
    4. Caching for performance
    """
    
    def __init__(self, 
                 use_optimized_model: bool = False,
                 optimized_model_path: Optional[str] = None,
                 cache_enabled: bool = True):
        """
        Initialize the emotion recognizer.
        
        Args:
            use_optimized_model: Whether to use ONNX optimized model
            optimized_model_path: Path to optimized model (if available)
            cache_enabled: Enable caching for lyrics and predictions
        """
        self.use_optimized_model = use_optimized_model
        self.cache_enabled = cache_enabled
        
        # Initialize components
        logger.info("Initializing Hindi Emotion Recognizer...")
        
        # Lyric acquisition
        self.lyric_fetcher = LyricAcquisition(cache_enabled=cache_enabled)
        
        # Text preprocessing
        self.preprocessor = HindiTextPreprocessor()
        
        # Emotion classifier
        if use_optimized_model and optimized_model_path:
            try:
                self.classifier = OptimizedEmotionClassifier(optimized_model_path)
                logger.info("Using optimized ONNX model")
            except Exception as e:
                logger.warning(f"Failed to load optimized model: {e}")
                logger.info("Falling back to standard transformer model")
                self.classifier = HindiEmotionClassifier()
        else:
            self.classifier = HindiEmotionClassifier()
        
        # Prediction cache
        self.prediction_cache = {} if cache_enabled else None
        
        logger.info("Hindi Emotion Recognizer initialized successfully")
    
    def predict_emotion(self, 
                       song_title: str, 
                       artist: str = "",
                       lyrics: Optional[str] = None,
                       return_detailed: bool = False) -> Dict:
        """
        Predict emotion for a Hindi song.
        
        Args:
            song_title: Name of the song
            artist: Artist name (helps with lyric acquisition)
            lyrics: Pre-provided lyrics (skips acquisition step)
            return_detailed: Return detailed analysis including preprocessing stats
            
        Returns:
            Dictionary with emotion prediction and metadata
        """
        start_time = time.time()
        
        # Create cache key
        cache_key = f"{song_title.lower()}_{artist.lower()}" if self.cache_enabled else None
        
        # Check prediction cache
        if cache_key and self.prediction_cache and cache_key in self.prediction_cache:
            logger.info(f"Retrieved prediction from cache for: {song_title}")
            cached_result = self.prediction_cache[cache_key].copy()
            cached_result['cached'] = True
            return cached_result
        
        result = {
            'song_title': song_title,
            'artist': artist,
            'emotion': 'unknown',
            'confidence': 0.0,
            'processing_time': 0.0,
            'cached': False,
            'success': False
        }
        
        try:
            # Step 1: Get lyrics (if not provided)
            if lyrics is None:
                logger.info(f"Acquiring lyrics for: {song_title} by {artist}")
                lyrics = self.lyric_fetcher.get_lyrics(song_title, artist)
                
                if not lyrics:
                    result['error'] = 'Failed to acquire lyrics'
                    return result
            
            result['lyrics_length'] = len(lyrics)
            
            # Step 2: Preprocess lyrics
            logger.info("Preprocessing lyrics...")
            original_lyrics = lyrics
            processed_lyrics = self.preprocessor.preprocess(
                lyrics, 
                remove_stop_words=False,  # Keep stop words for context
                preserve_structure=False   # Flatten for model input
            )
            
            if not processed_lyrics or len(processed_lyrics.strip()) < 10:
                result['error'] = 'Lyrics too short after preprocessing'
                return result
            
            # Step 3: Predict emotion
            logger.info("Predicting emotion...")
            if hasattr(self.classifier, 'predict_optimized'):
                # Optimized model
                prediction = self.classifier.predict_optimized(processed_lyrics)
            else:
                # Standard model
                prediction = self.classifier.predict_emotion(
                    processed_lyrics, 
                    return_probabilities=True
                )
            
            # Update result
            result.update({
                'emotion': prediction.get('emotion', 'unknown'),
                'confidence': prediction.get('confidence', 0.0),
                'success': True
            })
            
            # Add detailed information if requested
            if return_detailed:
                result.update({
                    'original_lyrics': original_lyrics,
                    'processed_lyrics': processed_lyrics,
                    'preprocessing_stats': self.preprocessor.get_text_stats(
                        original_lyrics, processed_lyrics
                    ),
                    'language_mix': self.preprocessor.detect_language_mix(original_lyrics),
                    'probabilities': prediction.get('probabilities', {}),
                    'raw_prediction': prediction.get('raw_prediction')
                })
            
            # Cache the result
            if cache_key and self.prediction_cache is not None:
                self.prediction_cache[cache_key] = result.copy()
            
        except Exception as e:
            logger.error(f"Prediction failed for {song_title}: {str(e)}")
            result['error'] = str(e)
        
        finally:
            result['processing_time'] = time.time() - start_time
        
        return result
    
    def predict_batch(self, 
                     songs: List[Dict[str, str]], 
                     return_detailed: bool = False) -> List[Dict]:
        """
        Predict emotions for multiple songs.
        
        Args:
            songs: List of dictionaries with 'title', 'artist', and optionally 'lyrics'
            return_detailed: Return detailed analysis for each song
            
        Returns:
            List of prediction results
        """
        results = []
        
        logger.info(f"Processing batch of {len(songs)} songs...")
        
        for i, song in enumerate(songs, 1):
            logger.info(f"Processing song {i}/{len(songs)}: {song.get('title', 'Unknown')}")
            
            result = self.predict_emotion(
                song_title=song.get('title', ''),
                artist=song.get('artist', ''),
                lyrics=song.get('lyrics'),
                return_detailed=return_detailed
            )
            
            results.append(result)
        
        return results
    
    def analyze_lyrics_structure(self, 
                               song_title: str, 
                               artist: str = "",
                               lyrics: Optional[str] = None) -> Dict:
        """
        Analyze emotional progression through different parts of the song.
        
        Args:
            song_title: Name of the song
            artist: Artist name
            lyrics: Pre-provided lyrics
            
        Returns:
            Detailed structural analysis
        """
        # Get lyrics if not provided
        if lyrics is None:
            lyrics = self.lyric_fetcher.get_lyrics(song_title, artist)
            if not lyrics:
                return {'error': 'Failed to acquire lyrics'}
        
        # Preprocess lyrics (preserve structure for analysis)
        processed_lyrics = self.preprocessor.preprocess(
            lyrics, 
            preserve_structure=True
        )
        
        # Use classifier's structural analysis
        if hasattr(self.classifier, 'analyze_lyrics_structure'):
            analysis = self.classifier.analyze_lyrics_structure(processed_lyrics)
            analysis['song_title'] = song_title
            analysis['artist'] = artist
            return analysis
        else:
            # Basic analysis for optimized model
            overall_prediction = self.predict_emotion(song_title, artist, lyrics)
            return {
                'song_title': song_title,
                'artist': artist,
                'overall_emotion': overall_prediction,
                'note': 'Detailed structural analysis not available with optimized model'
            }
    
    def get_statistics(self) -> Dict:
        """Get usage statistics and cache information."""
        stats = {
            'lyric_cache_stats': self.lyric_fetcher.get_cache_stats(),
            'prediction_cache_size': len(self.prediction_cache) if self.prediction_cache else 0,
            'using_optimized_model': self.use_optimized_model,
            'cache_enabled': self.cache_enabled
        }
        
        # Add model info
        if hasattr(self.classifier, 'get_model_info'):
            stats['model_info'] = self.classifier.get_model_info()
        
        return stats
    
    def clear_cache(self):
        """Clear all caches."""
        self.lyric_fetcher.clear_cache()
        if self.prediction_cache:
            self.prediction_cache.clear()
        logger.info("All caches cleared")
    
    def benchmark_performance(self, test_songs: Optional[List[Dict]] = None) -> Dict:
        """
        Benchmark the performance of the emotion recognition system.
        
        Args:
            test_songs: List of test songs, uses default if None
            
        Returns:
            Performance benchmarks
        """
        if test_songs is None:
            test_songs = [
                {'title': 'Tum Hi Ho', 'artist': 'Arijit Singh'},
                {'title': 'Kal Ho Naa Ho', 'artist': 'Sonu Nigam'},
                {'title': 'Chaiyya Chaiyya', 'artist': 'Sukhwinder Singh'},
                {'title': 'Ae Dil Hai Mushkil', 'artist': 'Arijit Singh'}
            ]
        
        logger.info(f"Benchmarking performance with {len(test_songs)} songs...")
        
        # Clear cache for fair benchmark
        original_cache_state = self.cache_enabled
        self.cache_enabled = False
        
        start_time = time.time()
        results = self.predict_batch(test_songs)
        total_time = time.time() - start_time
        
        # Restore cache state
        self.cache_enabled = original_cache_state
        
        # Calculate statistics
        successful_predictions = [r for r in results if r['success']]
        processing_times = [r['processing_time'] for r in successful_predictions]
        
        benchmark = {
            'total_songs': len(test_songs),
            'successful_predictions': len(successful_predictions),
            'success_rate': len(successful_predictions) / len(test_songs),
            'total_time': total_time,
            'average_time_per_song': total_time / len(test_songs),
            'min_processing_time': min(processing_times) if processing_times else 0,
            'max_processing_time': max(processing_times) if processing_times else 0,
            'average_processing_time': sum(processing_times) / len(processing_times) if processing_times else 0,
            'songs_per_minute': (len(test_songs) / total_time) * 60 if total_time > 0 else 0
        }
        
        logger.info(f"Benchmark completed: {benchmark['songs_per_minute']:.1f} songs/minute")
        return benchmark


# Convenience functions for easy usage
def predict_song_emotion(song_title: str, artist: str = "") -> str:
    """
    Simple function to get emotion for a song.
    
    Args:
        song_title: Name of the song
        artist: Artist name
        
    Returns:
        Emotion string
    """
    recognizer = HindiEmotionRecognizer()
    result = recognizer.predict_emotion(song_title, artist)
    return result.get('emotion', 'unknown')


def analyze_lyrics_text(lyrics: str) -> Dict:
    """
    Simple function to analyze emotion from lyrics text.
    
    Args:
        lyrics: Lyrics text
        
    Returns:
        Analysis results
    """
    recognizer = HindiEmotionRecognizer()
    result = recognizer.predict_emotion("", "", lyrics=lyrics, return_detailed=True)
    return result


# Example usage and testing
if __name__ == "__main__":
    # Initialize recognizer
    recognizer = HindiEmotionRecognizer(cache_enabled=True)
    
    # Test single song prediction
    print("=== Single Song Prediction ===")
    result = recognizer.predict_emotion("Tum Hi Ho", "Arijit Singh", return_detailed=True)
    print(f"Song: {result['song_title']} by {result['artist']}")
    print(f"Emotion: {result['emotion']} (confidence: {result.get('confidence', 0):.3f})")
    print(f"Processing time: {result['processing_time']:.3f}s")
    if 'language_mix' in result:
        print(f"Language mix: {result['language_mix']}")
    
    # Test batch prediction
    print("\n=== Batch Prediction ===")
    test_songs = [
        {'title': 'Tum Hi Ho', 'artist': 'Arijit Singh'},
        {'title': 'Kal Ho Naa Ho', 'artist': 'Sonu Nigam'},
        {'title': 'Chaiyya Chaiyya', 'artist': 'Sukhwinder Singh'}
    ]
    
    batch_results = recognizer.predict_batch(test_songs)
    for result in batch_results:
        print(f"{result['song_title']}: {result['emotion']} ({result.get('confidence', 0):.3f})")
    
    # Test lyrics analysis
    print("\n=== Direct Lyrics Analysis ===")
    sample_lyrics = "Dil crazy hai, control nahi hota, tere ishq mein main pagal ho gaya"
    lyrics_result = analyze_lyrics_text(sample_lyrics)
    print(f"Lyrics: {sample_lyrics}")
    print(f"Emotion: {lyrics_result['emotion']} (confidence: {lyrics_result.get('confidence', 0):.3f})")
    
    # Performance benchmark
    print("\n=== Performance Benchmark ===")
    benchmark = recognizer.benchmark_performance()
    print(f"Success rate: {benchmark['success_rate']:.1%}")
    print(f"Average time per song: {benchmark['average_processing_time']:.3f}s")
    print(f"Throughput: {benchmark['songs_per_minute']:.1f} songs/minute")
    
    # Statistics
    print("\n=== System Statistics ===")
    stats = recognizer.get_statistics()
    print(f"Lyric cache size: {stats['lyric_cache_stats']['cache_size']}")
    print(f"Prediction cache size: {stats['prediction_cache_size']}")
    print(f"Using optimized model: {stats['using_optimized_model']}")
