#!/usr/bin/env python3
"""
Test script for the enhanced Hindi Music Emotion Recognition system
with automatic lyric acquisition.
"""

import sys
import os
from pathlib import Path

# Add the project root and src directory to Python path
project_root = Path(__file__).parent
src_dir = project_root / "src"
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))

try:
    from lyric_acquisition import LyricAcquisition
    from simple_emotion_classifier import SimpleHindiEmotionClassifier
    from text_preprocessing import HindiTextPreprocessor
except ImportError:
    # Fallback to absolute imports
    from src.lyric_acquisition import LyricAcquisition
    from src.simple_emotion_classifier import SimpleHindiEmotionClassifier
    from src.text_preprocessing import HindiTextPreprocessor
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_lyric_acquisition():
    """Test the enhanced lyric acquisition system."""
    print("=" * 60)
    print("Testing Enhanced Hindi Music Emotion Recognition System")
    print("=" * 60)
    
    # Initialize components
    lyric_acquisition = LyricAcquisition()
    classifier = SimpleHindiEmotionClassifier()
    preprocessor = HindiTextPreprocessor()
    
    # Test songs
    test_songs = [
        {"title": "Tum Hi Ho", "artist": "Arijit Singh"},
        {"title": "Kal Ho Naa Ho", "artist": "Sonu Nigam"},
        {"title": "Vande Mataram", "artist": "A.R. Rahman"},
    ]
    
    print(f"\nTesting automatic lyric acquisition for {len(test_songs)} songs:")
    print("-" * 60)
    
    for i, song in enumerate(test_songs, 1):
        print(f"\n{i}. Testing: '{song['title']}' by {song['artist']}")
        
        try:
            # Get song information with automatic lyric acquisition
            song_info = lyric_acquisition.get_song_info(song['title'], song['artist'])
            
            if song_info and song_info.get('lyrics'):
                lyrics = song_info['lyrics']
                print(f"   ✓ Lyrics found! Length: {len(lyrics)} characters")
                print(f"   ✓ Source: {song_info.get('source', 'unknown')}")
                
                # Show first 100 characters of lyrics
                preview = lyrics[:100].replace('\n', ' ')
                print(f"   ✓ Preview: {preview}...")
                
                # Test emotion prediction
                processed_lyrics = preprocessor.preprocess(lyrics)
                prediction = classifier.predict_emotion(processed_lyrics)
                
                print(f"   ✓ Emotion: {prediction['emotion']} (confidence: {prediction['confidence']:.2f})")
                print(f"   ✓ Language info: {prediction.get('language_info', {})}")
                
            else:
                print(f"   ✗ No lyrics found for this song")
                
        except Exception as e:
            print(f"   ✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

def test_fallback_methods():
    """Test individual fallback methods."""
    print("\nTesting individual lyric acquisition methods:")
    print("-" * 60)
    
    lyric_acquisition = LyricAcquisition()
    test_song = {"title": "Tum Hi Ho", "artist": "Arijit Singh"}
    
    methods = [
        ("Gaana.com", lyric_acquisition._get_lyrics_from_gaana),
        ("Google Search", lyric_acquisition._get_lyrics_from_google_search),
        ("API (lyrics.ovh)", lyric_acquisition._get_lyrics_from_api),
        ("Genius", lyric_acquisition._get_lyrics_from_genius),
        ("AZLyrics", lyric_acquisition._get_lyrics_from_azlyrics),
        ("LyricFind", lyric_acquisition._get_lyrics_from_lyricfind)
    ]
    
    for method_name, method_func in methods:
        try:
            print(f"\nTesting {method_name}...")
            lyrics = method_func(test_song['title'], test_song['artist'])
            if lyrics:
                print(f"   ✓ Success! Found {len(lyrics)} characters")
            else:
                print(f"   ✗ No lyrics found")
        except Exception as e:
            print(f"   ✗ Error: {e}")

if __name__ == "__main__":
    test_lyric_acquisition()
    test_fallback_methods()
