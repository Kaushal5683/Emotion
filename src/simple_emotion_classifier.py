"""
Simple Emotion Classification Module
A lightweight alternative to the transformer-based classifier that works without heavy dependencies.
"""

import logging
from typing import Dict, List, Optional
import time

logger = logging.getLogger(__name__)


class SimpleHindiEmotionClassifier:
    """
    Lightweight emotion classifier for Hindi/Hinglish lyrics using rule-based approach.
    This serves as a fallback when transformer models are not available.
    """
    
    def __init__(self):
        """Initialize the simple emotion classifier."""
        self.emotion_keywords = {
            'romantic': [
                # Pure romantic words (positive love)
                'pyaar', 'ishq', 'mohabbat', 'saath', 'together', 'forever', 'always',
                'kiss', 'hug', 'embrace', 'sweetheart', 'darling', 'beautiful', 'lovely',
                'khubsurat', 'haseen', 'milna', 'paas', 'close', 'romance'
            ],
            'heartbreak': [
                # Heartbreak and lost love
                'bichhad', 'judai', 'alvida', 'goodbye', 'farewell', 'chala', 'gaya', 'gone',
                'broken', 'toot', 'gaya', 'kho', 'diya', 'lost', 'miss', 'yaad', 'memory',
                'bewafa', 'dhoka', 'betrayal', 'cheat', 'lie', 'jhooth', 'hurt', 'dard',
                'pain', 'tears', 'aansu', 'cry', 'rona', 'weep', 'sob', 'regret', 'pachtawa'
            ],
            'longing': [
                # Yearning and missing someone
                'intezaar', 'wait', 'waiting', 'kab', 'when', 'aayega', 'come', 'back',
                'door', 'far', 'away', 'dur', 'miss', 'yaad', 'remember', 'khwaabon',
                'dreams', 'sapne', 'wish', 'chaahta', 'want', 'desire', 'tamanna',
                'arzu', 'hope', 'umeed', 'asha', 'dekhna', 'milna', 'meet', 'dekhunga'
            ],
            'resignation': [
                # Acceptance and giving up
                'chod', 'diya', 'give', 'up', 'haar', 'gaya', 'defeat', 'accept',
                'maan', 'liya', 'samjh', 'gaya', 'understand', 'kya', 'kare', 'what', 'do',
                'kismat', 'fate', 'destiny', 'taqdeer', 'bhagya', 'naseeb', 'luck',
                'khatam', 'end', 'finish', 'bas', 'enough', 'thak', 'gaya', 'tired'
            ],
            'energetic': [
                # High energy words
                'nach', 'dance', 'chaiyya', 'josh', 'masti', 'celebration', 'party',
                'dhoom', 'rock', 'beat', 'rhythm', 'fast', 'quick', 'energy',
                'power', 'strong', 'loud', 'jump', 'move', 'action', 'zindabad'
            ],
            'melancholic': [
                # General sadness and melancholy
                'mushkil', 'sad', 'udaas', 'gham', 'dukh', 'sorrow', 'grief',
                'alone', 'akela', 'lonely', 'tanhai', 'solitude', 'empty', 'khaali',
                'dark', 'andhera', 'night', 'raat', 'rain', 'baarish', 'clouds', 'badal'
            ],
            'happy': [
                # Happy/joyful words
                'khushi', 'happy', 'smile', 'hasna', 'muskurana', 'celebration',
                'joy', 'anand', 'cheerful', 'bright', 'ujala', 'sun', 'suraj', 'light',
                'laugh', 'hansna', 'fun', 'mazaa', 'good', 'accha', 'great', 'wonderful'
            ],
            'peaceful': [
                # Calm/peaceful words
                'shanti', 'sukoon', 'peaceful', 'calm', 'dhoop', 'chaanv', 'quiet',
                'chup', 'still', 'gentle', 'soft', 'slow', 'rest', 'aaram', 'sleep',
                'neend', 'dream', 'sapna', 'meditation', 'nature', 'prakriti', 'sky'
            ],
            'angry': [
                # Angry/aggressive words
                'gussa', 'angry', 'mad', 'fight', 'ladai', 'war', 'jung', 'battle',
                'rage', 'fury', 'hate', 'nafrat', 'enemy', 'dushman', 'destroy',
                'fire', 'aag', 'burn', 'jalna', 'storm', 'toofan', 'fierce'
            ],
            'devotional': [
                # Religious/spiritual words
                'bhagwan', 'god', 'allah', 'ram', 'krishna', 'shiva', 'mata', 'devi',
                'prayer', 'prarthna', 'mandir', 'temple', 'masjid', 'church', 'gurdwara',
                'bhajan', 'kirtan', 'aarti', 'puja', 'worship', 'divine', 'sacred',
                'holy', 'blessed', 'grace', 'kripa', 'ashirwad', 'darshan', 'moksha', 'ganesha', 'shiva'
            ],
            'patriotic': [
                # National/patriotic words
                'desh', 'country', 'bharat', 'hindustan', 'india', 'tiranga', 'flag',
                'vande', 'mataram', 'jai', 'hind', 'azadi', 'freedom', 'swatantrata',
                'shaheed', 'martyr', 'soldier', 'sainik', 'border', 'sarhad', 'jung',
                'victory', 'jeet', 'vijay', 'unity', 'ekta', 'rashtra', 'nation'
            ],
            'nostalgic': [
                # Memories and past
                'bachpan', 'childhood', 'yaadein', 'memories', 'purane', 'old', 'din',
                'days', 'waqt', 'time', 'past', 'beetey', 'gone', 'phir', 'again',
                'kabhi', 'sometime', 'pehle', 'before', 'school', 'college', 'dost',
                'friends', 'ghar', 'home', 'maa', 'papa', 'family', 'parivaar'
            ],
            'celebratory': [
                # Festival and celebration
                'jashn', 'celebration', 'tyohar', 'festival', 'diwali', 'holi', 'eid',
                'christmas', 'navratri', 'dussehra', 'karva', 'chauth', 'wedding', 'shaadi',
                'sangam', 'mehfil', 'party', 'dance', 'naach', 'gaana', 'music',
                'khushiyan', 'joy', 'mela', 'fair', 'rangoli', 'lights', 'pataka'
            ],
            'motivational': [
                # Inspiration and motivation
                'himmat', 'courage', 'hausla', 'confidence', 'vishwas', 'believe',
                'sapna', 'dream', 'lakshya', 'goal', 'target', 'mehnat', 'hard', 'work',
                'struggle', 'sangharsh', 'jeet', 'win', 'success', 'safalta', 'kamyabi',
                'badal', 'change', 'naya', 'new', 'shuru', 'start', 'aage', 'forward'
            ],
            'philosophical': [
                # Deep thoughts and life philosophy
                'zindagi', 'life', 'maut', 'death', 'jeena', 'marna', 'sach', 'truth',
                'jhooth', 'lie', 'dharma', 'karma', 'kismat', 'destiny', 'bhagya',
                'samay', 'time', 'duniya', 'world', 'insaan', 'human', 'rishta',
                'relationship', 'samjh', 'understand', 'gyaan', 'knowledge', 'buddhi'
            ],
            'playful': [
                # Fun and mischievous
                'masti', 'fun', 'mazaak', 'joke', 'hasna', 'laugh', 'khel', 'play',
                'bachpana', 'childish', 'shaitani', 'mischief', 'pagal', 'crazy',
                'dil', 'se', 'heart', 'bindaas', 'carefree', 'tension', 'free',
                'chill', 'relax', 'enjoy', 'maza', 'entertainment', 'comedy'
            ]
        }
        
        # Emotion weights (balanced for better accuracy)
        self.emotion_weights = {
            'romantic': 1.0,      # Reduced bias
            'heartbreak': 1.2,    # Important emotion in Hindi songs
            'longing': 1.1,       # Common in Bollywood
            'resignation': 1.0,   # Philosophical songs
            'energetic': 1.1,
            'melancholic': 1.0,   # Renamed from 'sad'
            'happy': 1.0,
            'peaceful': 0.9,
            'angry': 0.8,
            'devotional': 1.3,    # Very common in Indian music
            'patriotic': 1.2,     # Strong cultural significance
            'nostalgic': 1.1,     # Popular theme in Bollywood
            'celebratory': 1.0,   # Festival songs
            'motivational': 1.0,  # Inspirational songs
            'philosophical': 0.9, # Deep/thoughtful songs
            'playful': 1.0        # Fun songs
        }
        
        logger.info("Simple Hindi Emotion Classifier initialized")
    
    def predict_emotion(self, text: str, return_probabilities: bool = False) -> Dict:
        """
        Predict emotion for given text using rule-based approach.
        
        Args:
            text: Input text (lyrics)
            return_probabilities: Whether to return probability scores
            
        Returns:
            Dictionary with emotion prediction and optional probabilities
        """
        if not text or not text.strip():
            return {"emotion": "neutral", "confidence": 0.0}
        
        text_lower = text.lower()
        
        # Calculate scores for each emotion with improved algorithm
        scores = {}
        words = text_lower.split()
        total_words = len(words)
        
        for emotion, keywords in self.emotion_keywords.items():
            # Count keyword matches with context awareness
            keyword_matches = 0
            for keyword in keywords:
                # Check for exact word matches and partial matches
                if keyword in text_lower:
                    # Bonus for exact word boundary matches
                    if any(keyword == word for word in words):
                        keyword_matches += 2
                    else:
                        keyword_matches += 1
            
            # Apply contextual scoring
            if keyword_matches > 0:
                # Density factor: more keywords in shorter text = higher confidence
                density_factor = keyword_matches / max(total_words, 10)
                
                # Apply emotion weight and density
                weighted_score = keyword_matches * self.emotion_weights[emotion] * (1 + density_factor)
                
                # Boost score for emotions with multiple strong indicators
                if keyword_matches >= 3:
                    weighted_score *= 1.3
                    
                scores[emotion] = weighted_score
            else:
                scores[emotion] = 0
        
        # Find the emotion with highest score
        if max(scores.values()) == 0:
            return {
                "emotion": "neutral",
                "confidence": 0.5,
                "raw_scores": scores if return_probabilities else None
            }
        
        predicted_emotion = max(scores, key=scores.get)
        max_score = scores[predicted_emotion]
        
        # Calculate confidence (0.5 to 0.95 range)
        confidence = min(0.95, 0.5 + (max_score * 0.15))
        
        result = {
            "emotion": predicted_emotion,
            "confidence": confidence
        }
        
        if return_probabilities:
            # Convert scores to probabilities
            total_score = sum(scores.values())
            if total_score > 0:
                probabilities = {emotion: score/total_score for emotion, score in scores.items()}
            else:
                probabilities = {emotion: 1.0/len(scores) for emotion in scores}
            
            result["probabilities"] = probabilities
            result["raw_scores"] = scores
        
        return result
    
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
    
    def analyze_lyrics_structure(self, lyrics: str) -> Dict:
        """
        Analyze emotion progression through different parts of lyrics.
        
        Args:
            lyrics: Full lyrics text
            
        Returns:
            Analysis of emotional progression
        """
        # Split lyrics into sections (by double newlines or every 4 lines)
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
        
        # Calculate average confidence
        avg_confidence = sum(s["confidence"] for s in section_emotions) / len(section_emotions) if section_emotions else 0
        
        return {
            "overall_emotion": overall_emotion,
            "section_analysis": section_emotions,
            "emotional_progression": [s["emotion"] for s in section_emotions],
            "average_confidence": avg_confidence,
            "total_sections": len(section_emotions)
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
                if line.strip():  # Skip empty lines
                    current_section.append(line)
                    # Group every 4 lines as a section
                    if len(current_section) >= 4:
                        sections.append('\n'.join(current_section))
                        current_section = []
            
            # Add remaining lines
            if current_section:
                sections.append('\n'.join(current_section))
        
        return [s.strip() for s in sections if s.strip()]
    
    def get_model_info(self) -> Dict:
        """Get information about the current model."""
        return {
            "model_type": "rule_based",
            "model_name": "SimpleHindiEmotionClassifier",
            "supported_emotions": list(self.emotion_keywords.keys()),
            "total_keywords": sum(len(keywords) for keywords in self.emotion_keywords.values()),
            "language_support": ["Hindi", "English", "Hinglish"],
            "features": ["keyword_matching", "weighted_scoring", "batch_processing", "structure_analysis"]
        }
    
    def add_custom_keywords(self, emotion: str, keywords: List[str]):
        """
        Add custom keywords for an emotion category.
        
        Args:
            emotion: Emotion category
            keywords: List of keywords to add
        """
        if emotion in self.emotion_keywords:
            self.emotion_keywords[emotion].extend(keywords)
            logger.info(f"Added {len(keywords)} keywords to {emotion} category")
        else:
            logger.warning(f"Unknown emotion category: {emotion}")
    
    def get_emotion_keywords(self, emotion: str) -> List[str]:
        """Get keywords for a specific emotion."""
        return self.emotion_keywords.get(emotion, [])


# Example usage and testing
if __name__ == "__main__":
    # Initialize classifier
    classifier = SimpleHindiEmotionClassifier()
    
    # Test with sample Hinglish lyrics
    test_lyrics = [
        "Tum hi ho, tum hi ho, jo vaada kiya nibhaana padega",
        "Dil crazy hai, control nahi hota, tere ishq mein pagal ho gaya",
        "Khushi ke pal kahan gaye, udaasi ne gher liya hai",
        "Nach le, nach le, saara jahan nach le",
        "Gussa aa raha hai, kya karu main",
        "Shanti se baith kar, mann ko sukoon mil gaya"
    ]
    
    print("=== Simple Emotion Classifier Test ===")
    for lyrics in test_lyrics:
        result = classifier.predict_emotion(lyrics, return_probabilities=True)
        print(f"Lyrics: {lyrics}")
        print(f"Emotion: {result['emotion']} (confidence: {result['confidence']:.3f})")
        
        # Show top 3 emotions
        if 'probabilities' in result:
            sorted_emotions = sorted(result['probabilities'].items(), 
                                   key=lambda x: x[1], reverse=True)[:3]
            print("Top emotions:", [f"{e}: {p:.3f}" for e, p in sorted_emotions])
        print("-" * 50)
    
    # Test structure analysis
    print("\n=== Structure Analysis Test ===")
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
