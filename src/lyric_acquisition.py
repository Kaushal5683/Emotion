"""
Lyric Acquisition Module for Hindi Music Emotion Recognition

This module provides robust lyric acquisition with multiple fallback methods:
1. Primary: lyrics.ovh API
2. Secondary: Web scraping from popular lyrics sites
3. Tertiary: Manual input fallback

Handles both Devanagari and Roman script Hindi lyrics.
"""

import requests
import time
import re
from typing import Optional, Dict, Any
from urllib.parse import quote
from bs4 import BeautifulSoup
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LyricAcquisition:
    """
    Robust lyric acquisition system with multiple fallback methods
    optimized for Hindi/Hinglish songs.
    """
    
    def __init__(self, cache_enabled: bool = True):
        self.cache_enabled = cache_enabled
        self.cache = {}
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 1.0  # seconds
    
    def get_lyrics(self, song_title: str, artist: str = "") -> Optional[str]:
        """
        Get lyrics for a song using multiple fallback methods.
        
        Args:
            song_title: Name of the song
            artist: Artist name (optional but recommended)
            
        Returns:
            Lyrics text or None if not found
        """
        # Check cache first
        cache_key = f"{song_title.lower()}_{artist.lower()}"
        if self.cache_enabled and cache_key in self.cache:
            logger.info(f"Retrieved lyrics from cache for: {song_title}")
            return self.cache[cache_key]
        
        # Clean inputs
        song_title = self._clean_song_title(song_title)
        artist = self._clean_artist_name(artist)
        
        # Try multiple methods in order of preference
        methods = [
            self._get_lyrics_from_gaana,
            self._get_lyrics_from_google_search,
            self._get_lyrics_from_api,
            self._get_lyrics_from_genius,
            self._get_lyrics_from_azlyrics,
            self._get_lyrics_from_lyricfind
        ]
        
        for method in methods:
            try:
                lyrics = method(song_title, artist)
                if lyrics and len(lyrics.strip()) > 50:  # Minimum viable lyrics length
                    # Cache the result
                    if self.cache_enabled:
                        self.cache[cache_key] = lyrics
                    logger.info(f"Successfully retrieved lyrics for: {song_title}")
                    return lyrics
            except Exception as e:
                logger.warning(f"Method {method.__name__} failed: {str(e)}")
                continue
        
        logger.error(f"Failed to retrieve lyrics for: {song_title} by {artist}")
        return None
    
    def _clean_song_title(self, title: str) -> str:
        """Clean and normalize song title for better matching."""
        # Remove common suffixes and prefixes
        title = re.sub(r'\s*\(.*?\)\s*', '', title)  # Remove parentheses content
        title = re.sub(r'\s*\[.*?\]\s*', '', title)  # Remove bracket content
        title = re.sub(r'\s*-\s*.*$', '', title)     # Remove everything after dash
        title = title.strip()
        return title
    
    def _clean_artist_name(self, artist: str) -> str:
        """Clean and normalize artist name."""
        # Handle multiple artists
        artist = re.split(r'[,&]', artist)[0].strip()
        return artist
    
    def _rate_limit(self):
        """Implement rate limiting to be respectful to APIs."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)
        self.last_request_time = time.time()
    
    def _get_lyrics_from_api(self, song_title: str, artist: str) -> Optional[str]:
        """
        Primary method: Get lyrics from lyrics.ovh API.
        Free API with good coverage of international songs.
        """
        self._rate_limit()
        
        url = f"https://api.lyrics.ovh/v1/{quote(artist)}/{quote(song_title)}"
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            if 'lyrics' in data and data['lyrics']:
                return self._clean_lyrics(data['lyrics'])
                
        except requests.exceptions.RequestException as e:
            logger.warning(f"API request failed: {e}")
        except Exception as e:
            logger.warning(f"API parsing failed: {e}")
            
        return None
    
    def _get_lyrics_from_genius(self, song_title: str, artist: str) -> Optional[str]:
        """
        Secondary method: Scrape from Genius (good for Hindi songs).
        """
        self._rate_limit()
        
        # Search for the song
        search_query = f"{song_title} {artist} lyrics"
        search_url = f"https://genius.com/search?q={quote(search_query)}"
        
        try:
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the first song result
            song_links = soup.find_all('a', class_='mini_card')
            if not song_links:
                return None
            
            # Get the first result's URL
            song_url = "https://genius.com" + song_links[0]['href']
            
            # Get lyrics from the song page
            song_response = self.session.get(song_url, timeout=15)
            song_response.raise_for_status()
            
            song_soup = BeautifulSoup(song_response.content, 'html.parser')
            
            # Find lyrics container (Genius uses various class names)
            lyrics_containers = song_soup.find_all(['div'], 
                                                 class_=re.compile(r'lyrics|Lyrics'))
            
            if lyrics_containers:
                lyrics_text = ""
                for container in lyrics_containers:
                    lyrics_text += container.get_text(separator='\n')
                
                if lyrics_text:
                    return self._clean_lyrics(lyrics_text)
                    
        except Exception as e:
            logger.warning(f"Genius scraping failed: {e}")
            
        return None
    
    def _get_lyrics_from_azlyrics(self, song_title: str, artist: str) -> Optional[str]:
        """
        Tertiary method: Scrape from AZLyrics.
        """
        self._rate_limit()
        
        # AZLyrics URL format
        artist_clean = re.sub(r'[^a-zA-Z0-9]', '', artist.lower())
        song_clean = re.sub(r'[^a-zA-Z0-9]', '', song_title.lower())
        
        url = f"https://www.azlyrics.com/lyrics/{artist_clean}/{song_clean}.html"
        
        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find lyrics div (AZLyrics specific structure)
            lyrics_div = soup.find('div', class_='')
            if lyrics_div and not lyrics_div.get('class'):
                lyrics_text = lyrics_div.get_text(separator='\n')
                if lyrics_text and len(lyrics_text.strip()) > 50:
                    return self._clean_lyrics(lyrics_text)
                    
        except Exception as e:
            logger.warning(f"AZLyrics scraping failed: {e}")
            
        return None
    
    def _get_lyrics_from_gaana(self, song_title: str, artist: str) -> Optional[str]:
        """
        Get lyrics from Gaana.com - India's popular music streaming platform.
        """
        self._rate_limit()
        
        try:
            # Create search query for Gaana
            search_query = f"{song_title} {artist}".strip()
            search_url = f"https://gaana.com/search/{quote(search_query)}"
            
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for song links in search results
            song_links = soup.find_all('a', href=re.compile(r'/song/'))
            
            if not song_links:
                # Try alternative search approach
                search_url = f"https://gaana.com/lyrics/search?q={quote(search_query)}"
                response = self.session.get(search_url, timeout=15)
                response.raise_for_status()
                soup = BeautifulSoup(response.content, 'html.parser')
                song_links = soup.find_all('a', href=re.compile(r'/lyrics/'))
            
            # Try to get lyrics from the first few results
            for link in song_links[:3]:
                try:
                    song_href = link.get('href')
                    if song_href:
                        # Convert song URL to lyrics URL
                        if '/song/' in song_href:
                            lyrics_url = song_href.replace('/song/', '/lyrics/')
                        elif '/lyrics/' in song_href:
                            lyrics_url = song_href
                        else:
                            continue
                            
                        # Ensure full URL
                        if lyrics_url.startswith('/'):
                            lyrics_url = f"https://gaana.com{lyrics_url}"
                        
                        # Get lyrics from the specific song page
                        lyrics = self._scrape_gaana_lyrics(lyrics_url)
                        if lyrics:
                            return lyrics
                            
                except Exception as e:
                    logger.warning(f"Failed to get lyrics from Gaana link: {e}")
                    continue
                    
        except Exception as e:
            logger.warning(f"Gaana search failed: {e}")
            
        return None
    
    def _scrape_gaana_lyrics(self, lyrics_url: str) -> Optional[str]:
        """
        Scrape lyrics from a specific Gaana lyrics page.
        """
        try:
            response = self.session.get(lyrics_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Common selectors for Gaana lyrics
            lyrics_selectors = [
                'div.lyrics_content',
                'div.lyrics-content', 
                'div.lyric-content',
                'div.song-lyrics',
                'div.lyrics',
                'div[class*="lyrics"]',
                'div[id*="lyrics"]',
                'p.lyrics',
                'pre.lyrics'
            ]
            
            for selector in lyrics_selectors:
                lyrics_element = soup.select_one(selector)
                if lyrics_element:
                    lyrics_text = lyrics_element.get_text(separator='\n')
                    if lyrics_text and len(lyrics_text.strip()) > 50:
                        return self._clean_lyrics(lyrics_text)
            
            # Fallback: look for any div containing "lyrics" in class or id
            all_divs = soup.find_all('div')
            for div in all_divs:
                class_names = ' '.join(div.get('class', []))
                div_id = div.get('id', '')
                
                if 'lyrics' in class_names.lower() or 'lyrics' in div_id.lower():
                    lyrics_text = div.get_text(separator='\n')
                    if lyrics_text and len(lyrics_text.strip()) > 50:
                        # Filter out navigation and other non-lyric content
                        lines = lyrics_text.split('\n')
                        filtered_lines = []
                        for line in lines:
                            line = line.strip()
                            if (line and 
                                not line.lower().startswith(('home', 'search', 'login', 'sign up', 'download', 'app')) and
                                len(line) > 3):
                                filtered_lines.append(line)
                        
                        if len('\n'.join(filtered_lines)) > 50:
                            return self._clean_lyrics('\n'.join(filtered_lines))
                            
        except Exception as e:
            logger.warning(f"Failed to scrape Gaana lyrics from {lyrics_url}: {e}")
            
        return None
    
    def _get_lyrics_from_google_search(self, song_title: str, artist: str) -> Optional[str]:
        """
        Primary method: Use Google search to find lyrics from multiple sources.
        """
        self._rate_limit()
        
        # Create search query
        search_query = f"{song_title} {artist} lyrics hindi"
        search_url = f"https://www.google.com/search?q={quote(search_query)}"
        
        try:
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for direct lyrics in Google's knowledge panel
            lyrics_div = soup.find('div', {'data-lyricid': True})
            if lyrics_div:
                lyrics_text = lyrics_div.get_text(separator='\n')
                if lyrics_text and len(lyrics_text.strip()) > 50:
                    return self._clean_lyrics(lyrics_text)
            
            # Look for lyrics websites in search results
            search_results = soup.find_all('a', href=True)
            lyrics_sites = ['gaana.com', 'genius.com', 'azlyrics.com', 'lyrics.com', 'metrolyrics.com', 'lyricfind.com']
            
            for result in search_results[:10]:  # Check first 10 results
                href = result.get('href', '')
                if any(site in href for site in lyrics_sites):
                    try:
                        # Extract actual URL from Google's redirect
                        if '/url?q=' in href:
                            actual_url = href.split('/url?q=')[1].split('&')[0]
                            lyrics = self._scrape_lyrics_from_url(actual_url)
                            if lyrics:
                                return lyrics
                    except Exception as e:
                        logger.warning(f"Failed to scrape from {href}: {e}")
                        continue
                        
        except Exception as e:
            logger.warning(f"Google search failed: {e}")
            
        return None
    
    def _get_lyrics_from_lyricfind(self, song_title: str, artist: str) -> Optional[str]:
        """
        Additional method: LyricFind search.
        """
        self._rate_limit()
        
        search_query = f"{song_title} {artist}"
        search_url = f"https://www.lyricfind.com/search?q={quote(search_query)}"
        
        try:
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find first song result
            song_links = soup.find_all('a', href=re.compile(r'/lyrics/'))
            if song_links:
                song_url = "https://www.lyricfind.com" + song_links[0]['href']
                
                song_response = self.session.get(song_url, timeout=15)
                song_response.raise_for_status()
                
                song_soup = BeautifulSoup(song_response.content, 'html.parser')
                lyrics_div = song_soup.find('div', class_='lyrics')
                
                if lyrics_div:
                    lyrics_text = lyrics_div.get_text(separator='\n')
                    if lyrics_text and len(lyrics_text.strip()) > 50:
                        return self._clean_lyrics(lyrics_text)
                        
        except Exception as e:
            logger.warning(f"LyricFind scraping failed: {e}")
            
        return None
    
    def _scrape_lyrics_from_url(self, url: str) -> Optional[str]:
        """
        Generic lyrics scraper for various websites.
        """
        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Common selectors for lyrics across different sites
            lyrics_selectors = [
                'div[data-lyrics-container="true"]',  # Genius
                'div.lyrics_content',                 # Gaana
                'div.lyrics-content',                 # Gaana alternative
                'div.lyrics',                         # General
                'div.lyricsh',                        # AZLyrics
                'div.songLyricsV14',                  # LyricsMode
                'pre.lyricbox',                       # LyricWiki
                'div.lyricsbox',                      # Various
                'div.lyrics-body',                    # Various
                'div.content'                         # Fallback
            ]
            
            for selector in lyrics_selectors:
                lyrics_element = soup.select_one(selector)
                if lyrics_element:
                    lyrics_text = lyrics_element.get_text(separator='\n')
                    if lyrics_text and len(lyrics_text.strip()) > 50:
                        return self._clean_lyrics(lyrics_text)
                        
        except Exception as e:
            logger.warning(f"URL scraping failed for {url}: {e}")
            
        return None
    
    def get_song_info(self, song_title: str, artist: str = "") -> Dict[str, Any]:
        """
        Get comprehensive song information including lyrics, artist details, and metadata.
        """
        song_info = {
            'title': song_title,
            'artist': artist,
            'lyrics': None,
            'source': None,
            'metadata': {}
        }
        
        # Get lyrics
        lyrics = self.get_lyrics(song_title, artist)
        if lyrics:
            song_info['lyrics'] = lyrics
            song_info['source'] = 'web_search'
        
        # Try to get additional metadata from Google search
        try:
            search_query = f"{song_title} {artist} song information"
            search_url = f"https://www.google.com/search?q={quote(search_query)}"
            
            response = self.session.get(search_url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for knowledge panel information
            info_divs = soup.find_all('div', class_=re.compile(r'kno-rdesc|kno-desc'))
            for div in info_divs:
                text = div.get_text().strip()
                if text and len(text) > 20:
                    song_info['metadata']['description'] = text[:500]
                    break
                    
        except Exception as e:
            logger.warning(f"Failed to get song metadata: {e}")
        
        return song_info
    
    def _clean_lyrics(self, lyrics: str) -> str:
        """
        Clean and normalize lyrics text.
        Handles both Devanagari and Roman script.
        """
        if not lyrics:
            return ""
        
        # Remove common metadata
        lyrics = re.sub(r'\[.*?\]', '', lyrics)  # Remove [Verse], [Chorus] etc.
        lyrics = re.sub(r'\(.*?\)', '', lyrics)  # Remove parenthetical notes
        
        # Remove URLs and email addresses
        lyrics = re.sub(r'http[s]?://\S+', '', lyrics)
        lyrics = re.sub(r'\S+@\S+', '', lyrics)
        
        # Remove excessive whitespace
        lyrics = re.sub(r'\n\s*\n', '\n\n', lyrics)  # Multiple newlines to double
        lyrics = re.sub(r'[ \t]+', ' ', lyrics)      # Multiple spaces to single
        
        # Remove common footer text
        footer_patterns = [
            r'.*lyrics.*powered.*by.*',
            r'.*submit.*corrections.*',
            r'.*visit.*for.*more.*',
        ]
        
        for pattern in footer_patterns:
            lyrics = re.sub(pattern, '', lyrics, flags=re.IGNORECASE)
        
        return lyrics.strip()
    
    def clear_cache(self):
        """Clear the lyrics cache."""
        self.cache.clear()
        logger.info("Lyrics cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'cache_size': len(self.cache),
            'cache_enabled': self.cache_enabled,
            'cached_songs': list(self.cache.keys())
        }


# Example usage and testing
if __name__ == "__main__":
    # Test the lyric acquisition system
    lyric_fetcher = LyricAcquisition()
    
    # Test with popular Hindi songs
    test_songs = [
        ("Tum Hi Ho", "Arijit Singh"),
        ("Kal Ho Naa Ho", "Sonu Nigam"),
        ("Chaiyya Chaiyya", "Sukhwinder Singh")
    ]
    
    for song, artist in test_songs:
        print(f"\n--- Testing: {song} by {artist} ---")
        lyrics = lyric_fetcher.get_lyrics(song, artist)
        if lyrics:
            print(f"✓ Found lyrics ({len(lyrics)} characters)")
            print(f"Preview: {lyrics[:200]}...")
        else:
            print("✗ No lyrics found")
    
    # Print cache stats
    print(f"\nCache stats: {lyric_fetcher.get_cache_stats()}")
