"""
Text Preprocessing Module for Hindi/Hinglish Lyrics

Handles the unique challenges of preprocessing Hindi song lyrics:
- Devanagari and Roman script normalization
- Code-mixed (Hinglish) text handling
- Lyrical structure preservation
- Noise removal while maintaining semantic content
"""

import re
import string
from typing import List, Optional, Dict
import unicodedata
import logging

logger = logging.getLogger(__name__)


class HindiTextPreprocessor:
    """
    Specialized text preprocessor for Hindi/Hinglish lyrics.
    Optimized for transformer model input while preserving semantic meaning.
    """
    
    def __init__(self):
        # Common Hindi stop words (both Devanagari and Roman)
        self.hindi_stop_words = {
            # Devanagari
            'और', 'का', 'के', 'की', 'को', 'में', 'से', 'पर', 'है', 'हैं', 'था', 'थे', 'थी',
            'होगा', 'होगी', 'होंगे', 'कि', 'जो', 'यह', 'वह', 'इस', 'उस', 'तो', 'भी', 'नहीं',
            # Roman/Transliterated
            'aur', 'ka', 'ke', 'ki', 'ko', 'mein', 'se', 'par', 'hai', 'hain', 'tha', 'the', 'thi',
            'hoga', 'hogi', 'honge', 'ki', 'jo', 'yeh', 'voh', 'is', 'us', 'to', 'bhi', 'nahi'
        }
        
        # English stop words (minimal set to preserve meaning in lyrics)
        self.english_stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with'
        }
        
        # Lyrical markers to preserve (these carry emotional weight)
        self.preserve_markers = {
            'oh', 'ah', 'hey', 'ho', 'la', 'na', 're', 'o', 'arre', 'oye', 'yaar'
        }
        
        # Devanagari Unicode range
        self.devanagari_range = (0x0900, 0x097F)
    
    def preprocess(self, text: str, remove_stop_words: bool = False, 
                  preserve_structure: bool = True) -> str:
        """
        Main preprocessing pipeline for Hindi/Hinglish lyrics.
        
        Args:
            text: Raw lyrics text
            remove_stop_words: Whether to remove stop words (use carefully with lyrics)
            preserve_structure: Whether to maintain line breaks and verse structure
            
        Returns:
            Preprocessed text ready for transformer input
        """
        if not text or not text.strip():
            return ""
        
        # Step 1: Basic cleaning
        text = self._basic_cleaning(text)
        
        # Step 2: Normalize scripts
        text = self._normalize_scripts(text)
        
        # Step 3: Handle repetitions (common in songs)
        text = self._handle_repetitions(text)
        
        # Step 4: Clean punctuation (preserve emotional punctuation)
        text = self._clean_punctuation(text)
        
        # Step 5: Normalize whitespace
        text = self._normalize_whitespace(text, preserve_structure)
        
        # Step 6: Optional stop word removal (be careful with lyrics!)
        if remove_stop_words:
            text = self._remove_stop_words(text)
        
        # Step 7: Final validation and cleanup
        text = self._final_cleanup(text)
        
        return text.strip()
    
    def _basic_cleaning(self, text: str) -> str:
        """Remove obvious noise and metadata."""
        # Remove URLs
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove common lyric metadata
        metadata_patterns = [
            r'\[.*?\]',  # [Verse], [Chorus], etc.
            r'<.*?>',    # HTML tags
            r'\(.*?lyrics.*?\)',  # (lyrics by...)
            r'\(.*?music.*?\)',   # (music by...)
            r'repeat\s*\d*\s*times?',  # repeat instructions
        ]
        
        for pattern in metadata_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        return text
    
    def _normalize_scripts(self, text: str) -> str:
        """
        Normalize mixed scripts and handle transliteration inconsistencies.
        """
        # Normalize Unicode (important for Devanagari)
        text = unicodedata.normalize('NFC', text)
        
        # Handle common transliteration variations
        transliteration_map = {
            'ph': 'f',
            'kh': 'k',
            'gh': 'g',
            'ch': 'c',
            'jh': 'j',
            'th': 't',
            'dh': 'd',
            'bh': 'b',
            'sh': 's',
            'zh': 'z'
        }
        
        # Apply transliteration normalization (case-insensitive)
        for old, new in transliteration_map.items():
            text = re.sub(old, new, text, flags=re.IGNORECASE)
        
        return text
    
    def _handle_repetitions(self, text: str) -> str:
        """
        Handle word repetitions common in songs while preserving emphasis.
        """
        # Reduce excessive repetitions (more than 3 times) to 2 times
        # This preserves emphasis while reducing noise
        text = re.sub(r'\b(\w+)(\s+\1){3,}', r'\1 \1', text, flags=re.IGNORECASE)
        
        # Handle character repetitions (haaaaaay -> haay)
        text = re.sub(r'([aeiouAEIOU])\1{2,}', r'\1\1', text)
        
        return text
    
    def _clean_punctuation(self, text: str) -> str:
        """
        Clean punctuation while preserving emotional markers.
        """
        # Preserve important emotional punctuation
        text = re.sub(r'[!]{2,}', '!', text)  # Multiple exclamations to single
        text = re.sub(r'[?]{2,}', '?', text)  # Multiple questions to single
        text = re.sub(r'[.]{3,}', '...', text)  # Multiple dots to ellipsis
        
        # Remove brackets and other metadata markers
        text = re.sub(r'[\[\](){}]', ' ', text)
        
        # Remove other special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\u0900-\u097F.!?,\n]', ' ', text)
        
        return text
    
    def _normalize_whitespace(self, text: str, preserve_structure: bool = True) -> str:
        """
        Normalize whitespace while optionally preserving verse structure.
        """
        if preserve_structure:
            # Preserve line breaks but normalize spacing
            lines = text.split('\n')
            normalized_lines = []
            
            for line in lines:
                # Normalize spaces within lines
                line = re.sub(r'\s+', ' ', line.strip())
                if line:  # Only add non-empty lines
                    normalized_lines.append(line)
            
            # Join with single newlines, but preserve paragraph breaks
            text = '\n'.join(normalized_lines)
            text = re.sub(r'\n\s*\n', '\n\n', text)  # Double newlines for paragraphs
        else:
            # Flatten to single line with normalized spacing
            text = re.sub(r'\s+', ' ', text)
        
        return text
    
    def _remove_stop_words(self, text: str) -> str:
        """
        Carefully remove stop words while preserving lyrical meaning.
        """
        words = text.split()
        filtered_words = []
        
        for word in words:
            word_lower = word.lower()
            
            # Always preserve emotional markers and interjections
            if word_lower in self.preserve_markers:
                filtered_words.append(word)
            # Remove only if it's a clear stop word and not emotionally significant
            elif (word_lower not in self.hindi_stop_words and 
                  word_lower not in self.english_stop_words):
                filtered_words.append(word)
            # Keep stop words if they're at the beginning/end of sentences (often important)
            elif len(filtered_words) == 0 or word.endswith(('.', '!', '?')):
                filtered_words.append(word)
        
        return ' '.join(filtered_words)
    
    def _final_cleanup(self, text: str) -> str:
        """Final validation and cleanup."""
        # Remove any remaining excessive whitespace
        text = re.sub(r'\s{3,}', ' ', text)
        
        # Ensure we have some content
        if len(text.strip()) < 10:
            logger.warning("Preprocessed text is very short, may have lost important content")
        
        return text
    
    def get_text_stats(self, original: str, processed: str) -> Dict[str, any]:
        """Get statistics about the preprocessing."""
        return {
            'original_length': len(original),
            'processed_length': len(processed),
            'reduction_ratio': 1 - (len(processed) / len(original)) if original else 0,
            'original_words': len(original.split()),
            'processed_words': len(processed.split()),
            'has_devanagari': any(self.devanagari_range[0] <= ord(c) <= self.devanagari_range[1] 
                                for c in original),
            'has_english': any(c.isascii() and c.isalpha() for c in original)
        }
    
    def detect_language_mix(self, text: str) -> Dict[str, float]:
        """
        Detect the proportion of different scripts in the text.
        Useful for understanding the code-mixing level.
        """
        if not text:
            return {'devanagari': 0.0, 'english': 0.0, 'other': 0.0}
        
        total_chars = len([c for c in text if c.isalpha()])
        if total_chars == 0:
            return {'devanagari': 0.0, 'english': 0.0, 'other': 0.0}
        
        devanagari_count = sum(1 for c in text 
                              if self.devanagari_range[0] <= ord(c) <= self.devanagari_range[1])
        english_count = sum(1 for c in text if c.isascii() and c.isalpha())
        other_count = total_chars - devanagari_count - english_count
        
        return {
            'devanagari': devanagari_count / total_chars,
            'english': english_count / total_chars,
            'other': other_count / total_chars
        }


# Example usage and testing
if __name__ == "__main__":
    preprocessor = HindiTextPreprocessor()
    
    # Test with various types of Hindi/Hinglish lyrics
    test_lyrics = [
        # Pure Hindi (Devanagari)
        "तुम ही हो, तुम ही हो\nजो वादा किया निभाना पड़ेगा",
        
        # Hinglish (Roman)
        "Dil crazy hai, control nahi hota\nTere ishq mein main pagal ho gaya",
        
        # Mixed script
        "यह love story है बहुत beautiful\nDil में है तेरा प्यार",
        
        # With metadata and noise
        "[Verse 1]\nTum hi ho (repeat 3 times)\nBandhu mere... (music fades)\nhttp://example.com"
    ]
    
    for i, lyrics in enumerate(test_lyrics, 1):
        print(f"\n--- Test {i} ---")
        print(f"Original: {repr(lyrics)}")
        
        processed = preprocessor.preprocess(lyrics)
        print(f"Processed: {repr(processed)}")
        
        stats = preprocessor.get_text_stats(lyrics, processed)
        print(f"Stats: {stats}")
        
        lang_mix = preprocessor.detect_language_mix(lyrics)
        print(f"Language mix: {lang_mix}")
