#!/usr/bin/env python3
"""
Command Line Interface for Hindi Music Emotion Recognition

Provides a simple CLI for testing the emotion recognition system
without needing to run the web server.
"""

import argparse
import sys
import json
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.hindi_emotion_recognizer import HindiEmotionRecognizer, predict_song_emotion, analyze_lyrics_text

def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def print_result(result: dict, detailed: bool = False):
    """Print the emotion recognition result in a formatted way."""
    print("\n" + "="*50)
    print(f"🎵 Song: {result.get('song_title', 'Unknown')}")
    if result.get('artist'):
        print(f"🎤 Artist: {result['artist']}")
    
    if result.get('success', False):
        emotion = result.get('emotion', 'unknown')
        confidence = result.get('confidence', 0)
        
        # Emotion emoji mapping
        emotion_emojis = {
            'happy': '😊',
            'sad': '😢', 
            'romantic': '💕',
            'angry': '😠',
            'peaceful': '😌',
            'energetic': '⚡',
            'positive': '😊',
            'negative': '😢',
            'neutral': '😐'
        }
        
        emoji = emotion_emojis.get(emotion, '🎭')
        print(f"{emoji} Emotion: {emotion.upper()}")
        print(f"📊 Confidence: {confidence:.1%}")
        print(f"⏱️  Processing Time: {result.get('processing_time', 0):.2f}s")
        
        if detailed and 'language_mix' in result:
            lang_mix = result['language_mix']
            print(f"\n🌐 Language Analysis:")
            print(f"   Hindi (Devanagari): {lang_mix.get('devanagari', 0):.1%}")
            print(f"   English/Roman: {lang_mix.get('english', 0):.1%}")
            print(f"   Other: {lang_mix.get('other', 0):.1%}")
        
        if detailed and 'probabilities' in result:
            print(f"\n📈 Emotion Probabilities:")
            for emotion, prob in result['probabilities'].items():
                print(f"   {emotion.capitalize()}: {prob:.1%}")
    else:
        print(f"❌ Analysis Failed: {result.get('error', 'Unknown error')}")
    
    print("="*50)

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Hindi Music Emotion Recognition CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s song "Tum Hi Ho" --artist "Arijit Singh"
  %(prog)s lyrics --text "Dil crazy hai, control nahi hota"
  %(prog)s batch songs.json
  %(prog)s benchmark
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Song analysis command
    song_parser = subparsers.add_parser('song', help='Analyze a single song')
    song_parser.add_argument('title', help='Song title')
    song_parser.add_argument('--artist', '-a', default='', help='Artist name')
    song_parser.add_argument('--lyrics', '-l', help='Provide lyrics directly')
    song_parser.add_argument('--detailed', '-d', action='store_true', help='Show detailed analysis')
    
    # Lyrics analysis command
    lyrics_parser = subparsers.add_parser('lyrics', help='Analyze lyrics text directly')
    lyrics_parser.add_argument('--text', '-t', required=True, help='Lyrics text to analyze')
    lyrics_parser.add_argument('--detailed', '-d', action='store_true', help='Show detailed analysis')
    
    # Batch analysis command
    batch_parser = subparsers.add_parser('batch', help='Analyze multiple songs from JSON file')
    batch_parser.add_argument('file', help='JSON file with songs list')
    batch_parser.add_argument('--output', '-o', help='Output file for results')
    
    # Benchmark command
    benchmark_parser = subparsers.add_parser('benchmark', help='Run performance benchmark')
    
    # Statistics command
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    
    # Global options
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize recognizer
    print("🚀 Initializing Hindi Emotion Recognizer...")
    recognizer = HindiEmotionRecognizer(cache_enabled=not args.no_cache)
    
    try:
        if args.command == 'song':
            # Single song analysis
            result = recognizer.predict_emotion(
                song_title=args.title,
                artist=args.artist,
                lyrics=args.lyrics,
                return_detailed=args.detailed
            )
            print_result(result, args.detailed)
            
        elif args.command == 'lyrics':
            # Direct lyrics analysis
            result = analyze_lyrics_text(args.text)
            print_result(result, args.detailed)
            
        elif args.command == 'batch':
            # Batch analysis
            try:
                with open(args.file, 'r', encoding='utf-8') as f:
                    songs_data = json.load(f)
                
                if not isinstance(songs_data, list):
                    print("❌ Error: JSON file should contain a list of songs")
                    return
                
                print(f"📦 Processing {len(songs_data)} songs...")
                results = recognizer.predict_batch(songs_data)
                
                # Print summary
                successful = sum(1 for r in results if r.get('success', False))
                print(f"\n📊 Batch Results: {successful}/{len(results)} successful")
                
                # Print individual results
                for result in results:
                    print_result(result, detailed=False)
                
                # Save results if output file specified
                if args.output:
                    with open(args.output, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=2, ensure_ascii=False)
                    print(f"💾 Results saved to: {args.output}")
                    
            except FileNotFoundError:
                print(f"❌ Error: File '{args.file}' not found")
            except json.JSONDecodeError:
                print(f"❌ Error: Invalid JSON in file '{args.file}'")
                
        elif args.command == 'benchmark':
            # Performance benchmark
            print("🏃 Running performance benchmark...")
            benchmark = recognizer.benchmark_performance()
            
            print("\n📈 Benchmark Results:")
            print(f"   Total songs: {benchmark['total_songs']}")
            print(f"   Success rate: {benchmark['success_rate']:.1%}")
            print(f"   Average time per song: {benchmark['average_processing_time']:.2f}s")
            print(f"   Throughput: {benchmark['songs_per_minute']:.1f} songs/minute")
            print(f"   Min/Max time: {benchmark['min_processing_time']:.2f}s / {benchmark['max_processing_time']:.2f}s")
            
        elif args.command == 'stats':
            # System statistics
            stats = recognizer.get_statistics()
            
            print("\n📊 System Statistics:")
            print(f"   Lyric cache size: {stats['lyric_cache_stats']['cache_size']}")
            print(f"   Prediction cache size: {stats['prediction_cache_size']}")
            print(f"   Using optimized model: {stats['using_optimized_model']}")
            print(f"   Cache enabled: {stats['cache_enabled']}")
            
            if 'model_info' in stats:
                model_info = stats['model_info']
                print(f"   Model: {model_info.get('model_name', 'Unknown')}")
                print(f"   Device: {model_info.get('device', 'Unknown')}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Operation cancelled by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
