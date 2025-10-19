#!/usr/bin/env python3
"""
NFO Generator for Jellyfin Media Server
Automatically creates NFO files for movies by querying TMDb API
"""

import os
import re
import sys
import time
import json
import logging
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from xml.dom import minidom
from datetime import datetime, timedelta

try:
    from tmdbv3api import TMDb, Movie
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Error: Missing required package. Please run: pip install -r requirements.txt")
    print(f"Details: {e}")
    sys.exit(1)

# Load environment variables
load_dotenv()

# Video file extensions to scan
VIDEO_EXTENSIONS = {'.mkv', '.mp4', '.avi', '.m4v', '.mov', '.wmv', '.flv', '.webm'}

# Configure logging (clean format without timestamps)
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class MovieNameParser:
    """Parse movie titles and years from folder/file names"""
    
    # Regex patterns for extracting movie info
    PATTERNS = [
        # Pattern: Movie Name (Year)
        r'^(.+?)\s*\((\d{4})\)',
        # Pattern: Movie Name (Unknown)
        r'^(.+?)\s*\(Unknown\)',
        # Pattern: Movie.Name.Year.Quality.mkv
        r'^(.+?)[.\s](\d{4})[.\s]',
        # Pattern: Movie Name Year
        r'^(.+?)\s+(\d{4})$',
    ]
    
    # Common quality/format tags to remove
    QUALITY_TAGS = [
        r'\d{3,4}p', r'BluRay', r'WEBRip', r'WEB-DL', r'DVDRip',
        r'x264', r'x265', r'h264', r'h265', r'HEVC', r'AAC',
        r'AC3', r'DTS', r'HDTV', r'BRRip', r'HDRip'
    ]
    
    @staticmethod
    def parse_movie_name(name: str) -> Tuple[str, Optional[int]]:
        """
        Extract movie title and year from folder/file name
        
        Args:
            name: Folder or file name
            
        Returns:
            Tuple of (title, year) where year can be None
        """
        # Remove file extension if present
        name = os.path.splitext(name)[0]
        
        # Try each pattern
        for pattern in MovieNameParser.PATTERNS:
            match = re.search(pattern, name, re.IGNORECASE)
            if match:
                title = match.group(1).strip()
                year = None
                if len(match.groups()) > 1 and match.group(2) != 'Unknown':
                    try:
                        year = int(match.group(2))
                    except (ValueError, TypeError):
                        pass
                
                # Clean up title
                title = MovieNameParser._clean_title(title)
                return title, year
        
        # If no pattern matches, return cleaned name without year
        return MovieNameParser._clean_title(name), None
    
    @staticmethod
    def _clean_title(title: str) -> str:
        """Remove quality tags and clean up title"""
        # Replace dots and underscores with spaces
        title = title.replace('.', ' ').replace('_', ' ')
        
        # Remove quality tags
        for tag in MovieNameParser.QUALITY_TAGS:
            title = re.sub(tag, '', title, flags=re.IGNORECASE)
        
        # Remove extra whitespace
        title = ' '.join(title.split())
        
        return title.strip()


class OpenRouterClient:
    """OpenRouter API client for LLM-based title normalization"""
    
    def __init__(self, api_key: str, model: str = "openai/gpt-4o-mini"):
        """
        Initialize OpenRouter client
        
        Args:
            api_key: OpenRouter API key
            model: Model to use (default: openai/gpt-4o-mini)
        """
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
    
    def normalize_title(self, title: str, year: Optional[int] = None) -> Optional[str]:
        """
        Use LLM to find official English movie title
        
        Args:
            title: Movie title (possibly in Polish or misspelled)
            year: Release year (optional)
            
        Returns:
            Normalized English title or None if failed
        """
        year_info = f" ({year})" if year else ""
        
        prompt = f"""You are a movie database expert. Find the OFFICIAL ENGLISH TITLE for this movie as it appears on TMDb and IMDB.

INPUT: {title}{year_info}

RULES:
1. Return ONLY the English title - no explanations, no extra text
2. If already in English, return as-is
3. For non-English titles, find the official English release title
4. Be precise - output will be used for exact database lookup
5. Handle common variations (misspellings, alternate spellings)

EXAMPLES:

Input: Król Lew (1994)
Output: The Lion King

Input: Mała Syrenka (1989)
Output: The Little Mermaid

Input: Asteriks I Obeliks Osiedle Bogow (2014)
Output: Asterix: The Mansions of the Gods

Input: Gdzie jest Dory (2016)
Output: Finding Dory

Input: Kraina lodu 2 (2019)
Output: Frozen II

Input: A Chrstmas Carol (2009)
Output: A Christmas Carol

Input: Aladdin (1992)
Output: Aladdin

Input: Epoka Lodowcowa (2002)
Output: Ice Age

Input: Potwory i spółka (2001)
Output: Monsters, Inc.

Now process this title:

Input: {title}{year_info}
Output:"""

        try:
            response = self._call_api(prompt, max_tokens=100)
            clean_title = self._clean_response(response)
            
            if self._validate_title(clean_title):
                return clean_title
            
            logger.debug(f"LLM response failed validation: '{response}'")
            return None
            
        except Exception as e:
            logger.warning(f"LLM API error: {e}")
            return None
    
    def _call_api(self, prompt: str, max_tokens: int = 100) -> str:
        """Call OpenRouter API"""
        import requests
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": 0.1,  # Low temperature for consistency
        }
        
        response = requests.post(self.base_url, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def _clean_response(self, response: str) -> str:
        """Clean LLM response to extract just the title"""
        clean = response.strip()
        
        # Remove quotes
        clean = clean.replace('"', '').replace("'", "")
        
        # Remove common prefixes
        clean = re.sub(r'^(Output:|Title:)\s*', '', clean, flags=re.IGNORECASE)
        
        # Remove newlines and extra whitespace
        clean = ' '.join(clean.split())
        
        return clean
    
    def _validate_title(self, title: str) -> bool:
        """Verify LLM returned a reasonable movie title"""
        if not title:
            return False
        
        # Length check
        if len(title) < 2 or len(title) > 150:
            return False
        
        # Must contain letters
        if not any(c.isalpha() for c in title):
            return False
        
        # Shouldn't be a full sentence
        if title.count('.') > 3 or title.count(',') > 5:
            return False
        
        # Shouldn't contain explanation phrases
        explanation_words = ['this is', 'the title', 'called', 'known as', 'also known', 'refers to']
        if any(word in title.lower() for word in explanation_words):
            return False
        
        return True


class TMDbClient:
    """TMDb API client with retry logic and error handling"""
    
    def __init__(self, api_key: str):
        """
        Initialize TMDb client
        
        Args:
            api_key: TMDb API key
        """
        self.tmdb = TMDb()
        self.tmdb.api_key = api_key
        self.tmdb.language = 'en'
        self.movie_api = Movie()
        
    def search_movie(self, title: str, year: Optional[int] = None, 
                     max_retries: int = 3) -> Optional[Dict]:
        """
        Search for a movie on TMDb
        
        Args:
            title: Movie title
            year: Release year (optional)
            max_retries: Maximum number of retry attempts
            
        Returns:
            Movie data dict or None if not found
        """
        for attempt in range(max_retries):
            try:
                # Search without year parameter (tmdbv3api doesn't support it)
                results = self.movie_api.search(title)
                
                # Validate we got a list
                if not results:
                    logger.debug(f"No results for '{title}' ({year})")
                    return None
                
                logger.debug(f"Got {len(results)} results for '{title}', type: {type(results)}")
                
                # tmdbv3api returns AsObj which is iterable but not a list
                # Validate results are movie objects with required attributes
                valid_results = []
                for r in results:
                    # Check for required attributes only
                    try:
                        if hasattr(r, 'id') and hasattr(r, 'title') and r.id and r.title:
                            valid_results.append(r)
                            logger.debug(f"Valid result: {r.title} ({r.id})")
                    except Exception as e:
                        logger.debug(f"Result validation failed: {e}")
                        continue
                
                if not valid_results:
                    logger.debug(f"No valid movie objects for '{title}' ({year})")
                    return None
                
                # Filter by year if provided (with ±1 year tolerance)
                if year:
                    filtered = [
                        r for r in valid_results 
                        if hasattr(r, 'release_date') and r.release_date
                        and len(r.release_date) >= 4
                        and abs(int(r.release_date[:4]) - year) <= 1
                    ]
                    if filtered:
                        valid_results = filtered
                
                # Select best match (highest popularity)
                best_match = max(valid_results, key=lambda x: getattr(x, 'popularity', 0))
                
                # Extract year from release_date
                movie_year = None
                if hasattr(best_match, 'release_date') and best_match.release_date:
                    try:
                        movie_year = int(best_match.release_date[:4])
                    except (ValueError, TypeError):
                        pass
                
                return {
                    'id': best_match.id,
                    'title': best_match.title,
                    'year': movie_year,
                    'popularity': getattr(best_match, 'popularity', 0)
                }
                
            except Exception as e:
                wait_time = 2 ** attempt  # Exponential backoff
                logger.warning(f"API error (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to search for '{title}' after {max_retries} attempts")
                    return None
        
        return None
    
    def get_imdb_id(self, tmdb_id: int, max_retries: int = 3) -> Optional[str]:
        """
        Get IMDB ID for a movie
        
        Args:
            tmdb_id: TMDb movie ID
            max_retries: Maximum number of retry attempts
            
        Returns:
            IMDB ID or None if not found
        """
        for attempt in range(max_retries):
            try:
                details = self.movie_api.details(tmdb_id)
                if hasattr(details, 'imdb_id') and details.imdb_id:
                    return details.imdb_id
                logger.warning(f"No IMDB ID found for TMDb ID {tmdb_id}")
                return None
                
            except Exception as e:
                wait_time = 2 ** attempt
                logger.warning(f"API error getting IMDB ID (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to get IMDB ID for TMDb ID {tmdb_id}")
                    return None
        
        return None


class NFOGenerator:
    """Generate NFO files in Jellyfin/Kodi format"""
    
    @staticmethod
    def create_nfo(title: str, year: Optional[int], imdb_id: str, 
                   tmdb_id: int, output_path: Path) -> bool:
        """
        Create NFO file with movie metadata
        
        Args:
            title: Movie title
            year: Release year
            imdb_id: IMDB ID
            tmdb_id: TMDb ID
            output_path: Path where NFO file should be created
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create XML structure
            root = ET.Element('movie')
            
            # Add title
            title_elem = ET.SubElement(root, 'title')
            title_elem.text = title
            
            # Add year if available
            if year:
                year_elem = ET.SubElement(root, 'year')
                year_elem.text = str(year)
            
            # Add IMDB ID
            imdb_elem = ET.SubElement(root, 'uniqueid', type='imdb', default='true')
            imdb_elem.text = imdb_id
            
            # Add TMDb ID
            tmdb_elem = ET.SubElement(root, 'uniqueid', type='tmdb')
            tmdb_elem.text = str(tmdb_id)
            
            # Format XML with proper indentation
            xml_str = NFOGenerator._prettify_xml(root)
            
            # Write to file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(xml_str)
            
            logger.debug(f"Created NFO: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create NFO at {output_path}: {e}")
            return False
    
    @staticmethod
    def _prettify_xml(elem: ET.Element) -> str:
        """Format XML with proper indentation"""
        rough_string = ET.tostring(elem, encoding='utf-8')
        reparsed = minidom.parseString(rough_string)
        return reparsed.toprettyxml(indent='    ', encoding='UTF-8').decode('utf-8')
    
    @staticmethod
    def backup_existing_nfo(nfo_path: Path) -> bool:
        """Create backup of existing NFO file"""
        try:
            if nfo_path.exists():
                backup_path = nfo_path.with_suffix('.nfo.bak')
                nfo_path.rename(backup_path)
                logger.debug(f"Backed up existing NFO to {backup_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to backup NFO {nfo_path}: {e}")
            return False


class MovieScanner:
    """Scan directories for movie files"""
    
    @staticmethod
    def find_video_files(directory: Path, recursive: bool = True) -> List[Path]:
        """
        Find all video files in directory
        
        Args:
            directory: Directory to scan
            recursive: Whether to scan subdirectories
            
        Returns:
            List of video file paths
        """
        video_files = []
        
        try:
            if recursive:
                for ext in VIDEO_EXTENSIONS:
                    video_files.extend(directory.rglob(f'*{ext}'))
            else:
                for ext in VIDEO_EXTENSIONS:
                    video_files.extend(directory.glob(f'*{ext}'))
            
            return sorted(video_files)
            
        except Exception as e:
            logger.error(f"Error scanning directory {directory}: {e}")
            return []


class ProblemTracker:
    """Track and manage movies that failed to get NFO files"""
    
    def __init__(self, db_path: Path = Path('nfo_problems.json')):
        """
        Initialize problem tracker
        
        Args:
            db_path: Path to problem database file
        """
        self.db_path = db_path
        self.problems = self._load()
    
    def _load(self) -> Dict:
        """Load problem database from file"""
        if self.db_path.exists():
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load problem database: {e}")
                return {"movies": {}}
        return {"movies": {}}
    
    def _save(self):
        """Save problem database to file"""
        try:
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(self.problems, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save problem database: {e}")
    
    def should_skip(self, video_path: Path, skip_recent_hours: int = 168) -> bool:
        """
        Check if movie should be skipped (recently failed)
        
        Args:
            video_path: Path to video file
            skip_recent_hours: Skip if failed within this many hours (default: 7 days)
            
        Returns:
            True if should skip, False otherwise
        """
        key = str(video_path)
        if key not in self.problems["movies"]:
            return False
        
        problem = self.problems["movies"][key]
        
        # Skip if ignored
        if problem.get("status") == "ignored":
            logger.debug(f"Skipping ignored movie: {video_path.name}")
            return True
        
        # Don't skip if resolved (folder was renamed)
        if problem.get("status") == "resolved":
            return False
        
        # Skip if recently attempted
        last_attempt = problem.get("last_attempt")
        if last_attempt and skip_recent_hours > 0:
            last_time = datetime.fromisoformat(last_attempt)
            if datetime.now() - last_time < timedelta(hours=skip_recent_hours):
                logger.debug(f"Skipping recently failed movie: {video_path.name}")
                return True
        
        return False
    
    def add_problem(self, video_path: Path, title: str, year: Optional[int], 
                   attempts: List[Dict]):
        """
        Add or update a problem entry
        
        Args:
            video_path: Path to video file
            title: Parsed title
            year: Parsed year
            attempts: List of attempt dictionaries
        """
        key = str(video_path)
        
        existing = self.problems["movies"].get(key, {})
        all_attempts = existing.get("attempts", []) + attempts
        
        self.problems["movies"][key] = {
            "status": "pending",
            "title_parsed": title,
            "year": year,
            "attempts": all_attempts[-10:],  # Keep last 10 attempts
            "last_attempt": datetime.now().isoformat(),
            "notes": existing.get("notes", "")
        }
        
        self._save()
    
    def mark_resolved(self, path_pattern: str):
        """Mark problems matching path pattern as resolved"""
        count = 0
        for key in list(self.problems["movies"].keys()):
            if path_pattern in key:
                self.problems["movies"][key]["status"] = "resolved"
                count += 1
        
        if count > 0:
            self._save()
            logger.info(f"Marked {count} problem(s) as resolved")
        else:
            logger.warning(f"No problems found matching: {path_pattern}")
    
    def mark_ignored(self, path_pattern: str):
        """Mark problems matching path pattern as ignored"""
        count = 0
        for key in list(self.problems["movies"].keys()):
            if path_pattern in key:
                self.problems["movies"][key]["status"] = "ignored"
                count += 1
        
        if count > 0:
            self._save()
            logger.info(f"Marked {count} problem(s) as ignored")
        else:
            logger.warning(f"No problems found matching: {path_pattern}")
    
    def generate_report(self, output_path: Path = Path('nfo_problem_report.txt')):
        """Generate human-readable problem report"""
        pending = {k: v for k, v in self.problems["movies"].items() 
                  if v.get("status") == "pending"}
        
        if not pending:
            logger.info("No pending problems to report")
            return
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("NFO Generation Problem Report\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"PENDING PROBLEMS ({len(pending)}):\n\n")
            
            for idx, (path, data) in enumerate(pending.items(), 1):
                f.write(f"{idx}. [PENDING] {data['title_parsed']}")
                if data.get('year'):
                    f.write(f" ({data['year']})")
                f.write("\n")
                f.write(f"   Path: {path}\n")
                f.write(f"   Attempts: {len(data.get('attempts', []))} ")
                f.write(f"(last: {data.get('last_attempt', 'N/A')})\n")
                
                # Show LLM suggestions if any
                llm_suggestions = [a.get('llm_suggestion') for a in data.get('attempts', []) 
                                 if a.get('llm_suggestion')]
                if llm_suggestions:
                    f.write(f"   LLM Suggestions: {', '.join(set(llm_suggestions))}\n")
                
                f.write("\n   ACTION: Verify folder name is correct, or manually rename\n\n")
            
            f.write("=" * 60 + "\n\n")
            f.write("COMMANDS:\n")
            f.write("- Mark resolved: python create_nfos.py --mark-resolved \"Movie Title\"\n")
            f.write("- Mark ignored: python create_nfos.py --mark-ignored \"Movie Title\"\n")
            f.write("- Retry all: python create_nfos.py . --retry-problems\n")
        
        logger.info(f"Problem report generated: {output_path}")
        logger.info(f"Found {len(pending)} pending problem(s)")


class NFOCreator:
    """Main orchestrator for NFO creation"""
    
    def __init__(self, api_key: str, force: bool = False, dry_run: bool = False,
                 use_llm: bool = False, llm_api_key: Optional[str] = None,
                 llm_model: str = "openai/gpt-4o-mini"):
        """
        Initialize NFO creator
        
        Args:
            api_key: TMDb API key
            force: Whether to overwrite existing NFO files
            dry_run: If True, don't actually create files
            use_llm: Whether to use LLM for title normalization
            llm_api_key: OpenRouter API key (optional)
            llm_model: LLM model to use (default: openai/gpt-4o-mini)
        """
        self.tmdb_client = TMDbClient(api_key)
        self.use_llm = use_llm
        self.llm_client = None
        
        if use_llm:
            if not llm_api_key:
                logger.warning("LLM enabled but no API key provided. LLM fallback disabled.")
                self.use_llm = False
            else:
                self.llm_client = OpenRouterClient(llm_api_key, llm_model)
                logger.info(f"LLM enabled: {llm_model}")
        
        self.force = force
        self.dry_run = dry_run
        self.stats = {
            'total': 0,
            'created': 0,
            'skipped': 0,
            'errors': 0,
            'llm_used': 0
        }
        self.errors = []
    
    def process_directory(self, directory: Path, recursive: bool = True):
        """
        Process all movies in directory
        
        Args:
            directory: Directory containing movies
            recursive: Whether to scan subdirectories
        """
        logger.info(f"Scanning directory: {directory}")
        
        video_files = MovieScanner.find_video_files(directory, recursive)
        self.stats['total'] = len(video_files)
        
        if not video_files:
            logger.warning("No video files found")
            return
        
        logger.info(f"Found {len(video_files)} video files\n")
        
        for idx, video_path in enumerate(video_files, 1):
            self._process_movie(video_path, idx)
        
        self._print_summary()
    
    def _process_movie(self, video_path: Path, index: int):
        """Process a single movie file"""
        # Get movie name from folder (preferred) or filename
        folder_name = video_path.parent.name
        file_name = video_path.stem
        
        # Try folder name first
        title, year = MovieNameParser.parse_movie_name(folder_name)
        
        # If folder name doesn't have useful info, try filename
        if not title or title == folder_name:
            title, year = MovieNameParser.parse_movie_name(file_name)
        
        # Check if NFO already exists
        nfo_path = video_path.parent / 'movie.nfo'
        if nfo_path.exists() and not self.force:
            # Silently skip - no log output
            self.stats['skipped'] += 1
            return
        
        logger.info(f"[{index}/{self.stats['total']}] {title}" + 
                   (f" ({year})" if year else ""))
        
        # Search TMDb (with LLM fallback if enabled)
        movie_data = self.tmdb_client.search_movie(title, year)
        
        # If no match and LLM is enabled, try LLM normalization
        if not movie_data and self.use_llm and self.llm_client:
            logger.info(f"  🤖 Trying LLM normalization...")
            normalized_title = self.llm_client.normalize_title(title, year)
            
            if normalized_title and normalized_title != title:
                logger.info(f"  💡 LLM suggests: '{normalized_title}'")
                movie_data = self.tmdb_client.search_movie(normalized_title, year)
                
                if movie_data:
                    self.stats['llm_used'] += 1
        
        if not movie_data:
            error_msg = f"No match found on TMDb for: {title}" + (f" ({year})" if year else "")
            logger.warning(f"  ❌ {error_msg}")
            self.errors.append(f"{video_path}: {error_msg}")
            self.stats['errors'] += 1
            return
        
        # Get IMDB ID
        imdb_id = self.tmdb_client.get_imdb_id(movie_data['id'])
        
        if not imdb_id:
            error_msg = f"No IMDB ID found for: {movie_data['title']}"
            logger.warning(f"  ❌ {error_msg}")
            self.errors.append(f"{video_path}: {error_msg}")
            self.stats['errors'] += 1
            return
        
        logger.info(f"  ✅ {movie_data['title']}" + 
                   (f" ({movie_data['year']})" if movie_data['year'] else "") +
                   f" [IMDB: {imdb_id}]")
        
        # Create NFO
        if self.dry_run:
            logger.info(f"  📝 Would create: movie.nfo")
            self.stats['created'] += 1
        else:
            # Backup existing if needed
            if nfo_path.exists() and self.force:
                NFOGenerator.backup_existing_nfo(nfo_path)
            
            success = NFOGenerator.create_nfo(
                title=movie_data['title'],
                year=movie_data['year'],
                imdb_id=imdb_id,
                tmdb_id=movie_data['id'],
                output_path=nfo_path
            )
            
            if success:
                logger.info(f"  💾 Created: movie.nfo")
                self.stats['created'] += 1
            else:
                logger.error(f"  ❌ Failed to create NFO")
                self.errors.append(f"{video_path}: Failed to write NFO file")
                self.stats['errors'] += 1
    
    def _print_summary(self):
        """Print processing summary"""
        logger.info("\n" + "="*60)
        logger.info("SUMMARY")
        logger.info("="*60)
        logger.info(f"Total files processed: {self.stats['total']}")
        logger.info(f"NFOs created: {self.stats['created']}")
        logger.info(f"Skipped (existing): {self.stats['skipped']}")
        logger.info(f"Errors: {self.stats['errors']}")
        if self.use_llm:
            logger.info(f"LLM assisted matches: {self.stats['llm_used']}")
        
        # Write errors to log file
        if self.errors:
            error_log = Path('nfo_errors.log')
            try:
                with open(error_log, 'w', encoding='utf-8') as f:
                    f.write("NFO Generation Errors\n")
                    f.write("="*60 + "\n\n")
                    for error in self.errors:
                        f.write(f"{error}\n")
                logger.info(f"\nErrors logged to: {error_log}")
            except Exception as e:
                logger.error(f"Failed to write error log: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Generate NFO files for Jellyfin from TMDb data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s /path/to/movies
  %(prog)s /path/to/movies --api-key YOUR_KEY
  %(prog)s /path/to/movies --force --dry-run
  %(prog)s . --recursive
        """
    )
    
    parser.add_argument(
        'directory',
        nargs='?',
        default='.',
        help='Directory containing movies (default: current directory)'
    )
    parser.add_argument(
        '--api-key',
        help='TMDb API key (or set TMDB_API_KEY environment variable)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Overwrite existing NFO files'
    )
    parser.add_argument(
        '--recursive',
        action='store_true',
        default=True,
        help='Scan subdirectories recursively (default: True)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be done without creating files'
    )
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Set logging level (default: INFO)'
    )
    parser.add_argument(
        '--use-llm',
        action='store_true',
        help='Enable LLM for title normalization (requires OpenRouter API key)'
    )
    parser.add_argument(
        '--llm-api-key',
        help='OpenRouter API key (or set OPENROUTER_API_KEY environment variable)'
    )
    parser.add_argument(
        '--llm-model',
        default='openai/gpt-4o-mini',
        help='LLM model to use via OpenRouter (default: openai/gpt-4o-mini)'
    )
    
    args = parser.parse_args()
    
    # Set log level
    logger.setLevel(getattr(logging, args.log_level))
    
    # Get API keys
    api_key = args.api_key or os.getenv('TMDB_API_KEY')
    llm_api_key = args.llm_api_key or os.getenv('OPENROUTER_API_KEY')
    
    if not api_key:
        logger.error("ERROR: TMDb API key not provided")
        logger.error("Please provide API key via --api-key or TMDB_API_KEY environment variable")
        logger.error("Get your API key from: https://www.themoviedb.org/settings/api")
        sys.exit(1)
    
    # Validate directory
    directory = Path(args.directory).resolve()
    if not directory.exists():
        logger.error(f"ERROR: Directory does not exist: {directory}")
        sys.exit(1)
    
    if not directory.is_dir():
        logger.error(f"ERROR: Not a directory: {directory}")
        sys.exit(1)
    
    # Run NFO creator
    try:
        creator = NFOCreator(
            api_key=api_key,
            force=args.force,
            dry_run=args.dry_run,
            use_llm=args.use_llm,
            llm_api_key=llm_api_key,
            llm_model=args.llm_model
        )
        creator.process_directory(directory, recursive=args.recursive)
    except KeyboardInterrupt:
        logger.info("\n\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()