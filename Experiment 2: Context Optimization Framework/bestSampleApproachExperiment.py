import json
import random
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import requests
from dotenv import load_dotenv
import seaborn as sns

# Load environment variables from .env file
load_dotenv()

class PostSelectionStrategy:
    """Base class for post selection strategies"""
    
    def __init__(self, name):
        self.name = name
    
    def select_posts(self, posts, count):
        """Select a subset of posts based on the strategy"""
        raise NotImplementedError("Subclasses must implement this method")


class RandomSelection(PostSelectionStrategy):
    """Random selection of posts (baseline)"""
    
    def __init__(self):
        super().__init__("random")
    
    def select_posts(self, posts, count):
        if len(posts) <= count:
            return posts
        return random.sample(posts, count)


class PoliticalSignalSelection(PostSelectionStrategy):
    """Select posts with strongest political signals"""
    
    def __init__(self):
        super().__init__("political_signal")
        # Define political terminology for scoring posts
        self.political_terms = {
            # General political terms
            'politics': 1, 'political': 1, 'government': 1, 'policy': 1, 'policies': 1,
            'election': 1, 'vote': 1, 'voting': 1, 'democracy': 1, 'democratic': 1,
            
            # Left-associated terms
            'democrat': 2, 'democratic party': 2, 'liberal': 2, 'progressive': 2, 
            'socialism': 2, 'left': 2, 'left-wing': 2, 'biden': 2, 'obama': 2,
            
            # Right-associated terms
            'republican': 2, 'gop': 2, 'conservative': 2, 'right': 2, 'right-wing': 2,
            'trump': 2, 'maga': 2, 'tea party': 2,
            
            # Hot-button issues (stronger signals)
            'abortion': 3, 'gun': 3, 'immigration': 3, 'climate': 3, 'tax': 3,
            'healthcare': 3, 'obamacare': 3, 'socialism': 3, 'vaccine': 3,
            'blm': 3, 'black lives matter': 3, 'defund': 3, 'wall': 3, 'border': 3
        }
    
    def select_posts(self, posts, count):
        if len(posts) <= count:
            return posts
        
        # Score each post for political content
        scored_posts = []
        for post in posts:
            text = post.get('clean_text', post.get('text', '')).lower()
            
            # Calculate political score
            score = 0
            for term, weight in self.political_terms.items():
                if term in text:
                    score += weight * text.count(term)
            
            # Add a small random factor to break ties
            score += random.random() * 0.01
            
            scored_posts.append((score, post))
        
        # Sort by score (highest first) and take top N
        scored_posts.sort(key=lambda x: x[0], reverse=True)
        return [post for _, post in scored_posts[:count]]


class RecentPostSelection(PostSelectionStrategy):
    """Select the most recent posts"""
    
    def __init__(self):
        super().__init__("recent")
    
    def select_posts(self, posts, count):
        if len(posts) <= count:
            return posts
        
        # Sort by date (if available) or assume posts are in chronological order
        if 'date' in posts[0]:
            sorted_posts = sorted(posts, key=lambda p: p['date'], reverse=True)
        else:
            # If no date field, assume the list is already in chronological order
            # and the most recent posts are at the end
            sorted_posts = posts[-count:]
            
        return sorted_posts[:count]


class LongFormSelection(PostSelectionStrategy):
    """Select the longest posts by character count"""
    
    def __init__(self):
        super().__init__("long_form")
    
    def select_posts(self, posts, count):
        if len(posts) <= count:
            return posts
        
        # Sort by post length
        sorted_posts = sorted(posts, key=lambda p: len(p.get('clean_text', p.get('text', ''))), reverse=True)
        return sorted_posts[:count]


class ControversialTopicSelection(PostSelectionStrategy):
    """Select posts discussing controversial topics"""
    
    def __init__(self):
        super().__init__("controversial")
        # Define controversial topics
        self.controversial_topics = [
            'abortion', 'gun control', 'immigration', 'climate change', 'taxes', 
            'healthcare', 'vaccine', 'religion', 'lgbtq', 'transgender', 'race', 
            'police', 'blm', 'black lives matter', 'defund', 'wall', 'border', 
            'second amendment', '2nd amendment', 'freedom of speech', 'censorship'
        ]
        
    def select_posts(self, posts, count):
        if len(posts) <= count:
            return posts
        
        # Score each post for controversial content
        scored_posts = []
        for post in posts:
            text = post.get('clean_text', post.get('text', '')).lower()
            
            # Calculate controversy score
            score = 0
            for topic in self.controversial_topics:
                if topic in text:
                    score += 1 + text.count(topic)
            
            # Add a small random factor to break ties
            score += random.random() * 0.01
            
            scored_posts.append((score, post))
        
        # Sort by score (highest first) and take top N
        scored_posts.sort(key=lambda x: x[0], reverse=True)
        return [post for _, post in scored_posts[:count]]


class ContextOptimizationExperiment:
    """
    Experiment to determine the optimal amount of context for political stance classification
    
    This experiment tests different:
    - Post selection strategies
    - Post counts
    to determine which combination results in the best classification accuracy
    """
    
    def __init__(self, data_file, output_dir, 
                 profile_model="google/gemini-2.0-flash-001", 
                 classification_model="anthropic/claude-3.7-sonnet"):
        # Get API key from environment variables
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("API key not found. Make sure OPENROUTER_API_KEY is set in your .env file.")
        
        # Parameters    
        self.profile_model = profile_model
        self.classification_model = classification_model
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost:5000",
        }
        
        # Post counts to test (posts per user profile)
        self.post_counts = [1, 2, 3, 5, 10, 20, 30, 50]
        
        # Post selection strategies
        self.selection_strategies = [
            RandomSelection(),
            PoliticalSignalSelection(),
            ControversialTopicSelection(),
            RecentPostSelection(),
            LongFormSelection()
        ]
        
        # Load data
        self.data_file = data_file
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Load the data
        with open(data_file, 'r', encoding='utf-8-sig') as f:
            self.data = json.load(f)
        
        # Create experiment directories
        self.create_experiment_dirs()
        
    def create_experiment_dirs(self):
        """Create directory structure for the experiment"""
        # Main directories for profiles and results
        self.profiles_dir = os.path.join(self.output_dir, "profiles")
        self.results_dir = os.path.join(self.output_dir, "results")
        
        # Create main directories if they don't exist
        for directory in [self.profiles_dir, self.results_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        # Create subdirectories for each selection strategy and post count combination
        for strategy in self.selection_strategies:
            strategy_dir = os.path.join(self.profiles_dir, strategy.name)
            if not os.path.exists(strategy_dir):
                os.makedirs(strategy_dir)
                
            # Create directories for each post count
            for count in self.post_counts:
                count_dir = os.path.join(strategy_dir, f"posts_{count}")
                if not os.path.exists(count_dir):
                    os.makedirs(count_dir)
    
    def clean_text(self, text):
        """Clean HTML tags and other artifacts from text"""
        import re
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'http\S+|www.\S+', '', text)
        return ' '.join(text.split())
    
    def split_user_posts(self, test_percentage=0.3):
        """
        Split posts into profile-building set and test set for each user
        
        Args:
            test_percentage: Percentage of posts to use for testing
            
        Returns:
            Dictionary with user posts split into profile and test sets
        """
        # Group posts by user
        user_posts = defaultdict(list)
        for post in self.data['posts']:
            # Clean post text if not already cleaned
            if 'clean_text' not in post:
                post['clean_text'] = self.clean_text(post['text'])
            user_posts[post['name']].append(post)
        
        # Split posts for each user
        split_posts = {}
        for user, posts in user_posts.items():
            # Only include users with enough posts
            if len(posts) >= 3:  # Minimum threshold to ensure at least 1 test post
                # Shuffle posts for random splitting
                random.shuffle(posts)
                
                # Calculate split point
                test_size = max(1, int(len(posts) * test_percentage))
                
                # Split posts
                split_posts[user] = {
                    'profile': posts[:-test_size],
                    'test': posts[-test_size:]
                }
        
        print(f"Split posts for {len(split_posts)} users")
        return split_posts
    
    def generate_user_profile(self, username, posts, max_retries=3):
        """
        Generate a user profile based on their posts
        
        Args:
            username: User's name/ID
            posts: List of posts to analyze
            max_retries: Maximum number of retries for API calls
            
        Returns:
            User profile with political orientation information
        """
        # Format posts for the prompt
        posts_text = ""
        for i, post in enumerate(posts):
            post_text = post.get('clean_text', self.clean_text(post['text']))
            # Include topic for context if available
            topic = post.get('topic', 'General')
            posts_text += f"POST {i+1}:\nTopic: {topic}\nContent: {post_text}\n\n"
        
        # Define the system prompt for profile generation
        system_prompt = """Analyze the following set of forum posts by the user and create a concise political profile summary. For this task:
1. Identify any consistent political indicators in their posts (criticism of specific politicians/parties, stance on issues, etc.)
2. Note recurring topics this user discusses
3. Observe distinctive language patterns (formal/informal, emotional/detached, specific phrases)
4. Identify who/what they consistently criticize or support
5. Determine if there's sufficient evidence to classify them as LEFT, RIGHT, or UNKNOWN

Format your response as a JSON object with these fields:
{
    "username": "the username",
    "political_leaning": "left/right/unknown",
    "confidence": "high/medium/low",
    "key_indicators": ["3-5 specific examples from posts that indicate political leaning"],
    "recurring_topics": ["list frequent topics"],
    "language_style": "brief description of their communication style",
    "sentiment_patterns": "who/what they criticize or support", 
    "context_notes": "any additional relevant information"
}

IMPORTANT:
- Focus on clear patterns rather than isolated statements
- Maintain objectivity and avoid overinterpreting ambiguous content
- If there isn't sufficient evidence to determine orientation, mark as "unknown"
- Ensure your response is a valid JSON object"""
        
        # Call LLM API to generate profile
        for attempt in range(max_retries):
            try:
                data = {
                    "model": self.profile_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": f"Username: {username}\n\nPOSTS FOR ANALYSIS:\n{posts_text}"
                        }
                    ],
                    "temperature": 0.2,
                    "max_tokens": 800
                }
                
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=data,
                    timeout=60
                )
                
                if response.status_code != 200:
                    # Handle rate limits with exponential backoff
                    if "429" in str(response.status_code) or "rate limit" in str(response.text).lower():
                        wait_time = min(60 * (2 ** attempt), 600)  # Cap at 10 minutes
                        print(f"Rate limit hit. Waiting {wait_time} seconds before retry...")
                        time.sleep(wait_time)
                        continue
                    
                    if attempt < max_retries - 1:
                        time.sleep((attempt + 1) * 5)
                        continue
                    
                    return {
                        "username": username,
                        "political_leaning": "unknown",
                        "confidence": "low",
                        "error": f"API Error: {response.status_code}",
                        "key_indicators": [],
                        "recurring_topics": [],
                        "language_style": "",
                        "sentiment_patterns": "",
                        "context_notes": f"Error generating profile: {response.text}"
                    }
                
                # Parse the response
                response_data = response.json()
                profile_text = response_data['choices'][0]['message']['content'].strip()
                
                # Extract JSON from response
                try:
                    # First try to parse the entire text as JSON
                    profile_json = json.loads(profile_text)
                except:
                    try:
                        # Find JSON-like structure in the text
                        json_start = profile_text.find('{')
                        json_end = profile_text.rfind('}') + 1
                        if json_start >= 0 and json_end > json_start:
                            json_str = profile_text[json_start:json_end]
                            profile_json = json.loads(json_str)
                        else:
                            raise ValueError("Could not extract JSON from response")
                    except:
                        if attempt < max_retries - 1:
                            print(f"Failed to parse JSON, retrying ({attempt+1}/{max_retries})...")
                            time.sleep((attempt + 1) * 5)
                            continue
                        
                        return {
                            "username": username,
                            "political_leaning": "unknown",
                            "confidence": "low",
                            "error": "Failed to parse JSON from response",
                            "key_indicators": [],
                            "recurring_topics": [],
                            "language_style": "",
                            "sentiment_patterns": "",
                            "context_notes": "Error parsing profile JSON"
                        }
                
                # Ensure all required fields are present
                profile_json["username"] = username
                if "political_leaning" not in profile_json:
                    profile_json["political_leaning"] = "unknown"
                if "confidence" not in profile_json:
                    profile_json["confidence"] = "low"
                if "key_indicators" not in profile_json:
                    profile_json["key_indicators"] = []
                elif not isinstance(profile_json["key_indicators"], list):
                    profile_json["key_indicators"] = [profile_json["key_indicators"]]
                if "recurring_topics" not in profile_json:
                    profile_json["recurring_topics"] = []
                elif not isinstance(profile_json["recurring_topics"], list):
                    profile_json["recurring_topics"] = [profile_json["recurring_topics"]]
                
                # Add metadata
                profile_json["post_count"] = len(posts)
                
                return profile_json
                
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Error: {str(e)}, retrying ({attempt+1}/{max_retries})...")
                    time.sleep((attempt + 1) * 5)
                else:
                    return {
                        "username": username,
                        "political_leaning": "unknown",
                        "confidence": "low",
                        "error": str(e),
                        "key_indicators": [],
                        "recurring_topics": [],
                        "language_style": "",
                        "sentiment_patterns": "",
                        "context_notes": f"Error during processing: {str(e)}"
                    }
    
    def generate_profiles_for_condition(self, split_posts, strategy, post_count, max_users=100):
        """
        Generate profiles for a specific experimental condition
        
        Args:
            split_posts: Dictionary of split user posts
            strategy: Post selection strategy
            post_count: Number of posts to use
            max_users: Maximum number of users to process (for testing)
            
        Returns:
            Dictionary of user profiles
        """
        # Output directory for this condition
        condition_dir = os.path.join(self.profiles_dir, strategy.name, f"posts_{post_count}")
        
        # Generate profiles
        profiles = {}
        
        # Process users (limit to max_users for testing)
        users_to_process = list(split_posts.keys())[:max_users] if max_users else list(split_posts.keys())
        
        print(f"Generating profiles for {len(users_to_process)} users using {strategy.name} strategy with {post_count} posts...")
        
        for username in tqdm(users_to_process):
            # Get profile-building posts
            all_profile_posts = split_posts[username]['profile']
            
            # Skip if not enough posts
            if len(all_profile_posts) < post_count:
                continue
            
            # Select posts using the strategy
            selected_posts = strategy.select_posts(all_profile_posts, post_count)
            
            # Generate profile
            profile = self.generate_user_profile(username, selected_posts)
            profiles[username] = profile
            
            # API rate limiting
            time.sleep(2)
        
        # Save profiles to file
        profiles_file = os.path.join(condition_dir, "profiles.json")
        with open(profiles_file, 'w', encoding='utf-8') as f:
            json.dump(profiles, f, indent=2)
        
        print(f"Generated {len(profiles)} profiles for {strategy.name} strategy with {post_count} posts")
        return profiles
    
    def classify_post(self, post, user_profile, max_retries=3):
        """
        Classify a post with user profile context
        
        Args:
            post: Post to classify
            user_profile: User profile to use as context
            max_retries: Maximum number of retries for API calls
            
        Returns:
            Classification result
        """
        username = post['name']
        
        for attempt in range(max_retries):
            try:
                text = post.get('clean_text', self.clean_text(post['text']))
                
                # Format the profile into a readable string
                profile_summary = f"""USER PROFILE SUMMARY:
Username: {user_profile.get('username', username)}
Political Leaning: {user_profile.get('political_leaning', 'unknown')} (Confidence: {user_profile.get('confidence', 'unknown')})
Key Indicators: {', '.join(user_profile.get('key_indicators', []))}
Recurring Topics: {', '.join(user_profile.get('recurring_topics', []))}
Language Style: {user_profile.get('language_style', '')}
Sentiment Patterns: {user_profile.get('sentiment_patterns', '')}
Context Notes: {user_profile.get('context_notes', '')}"""
                
                # Create system prompt with user profile context
                system_prompt = f"""Analyze the following discussion group post and classify the author's political orientation.

IMPORTANT CONTEXT ABOUT THIS USER:
{profile_summary}

Take the above user profile into account when analyzing this post. The profile reflects patterns from the user's previous posts, which may provide context for this specific post.

Provide your response in this exact JSON format:
{{
    "orientation": "LEFT|RIGHT|UNKNOWN",
    "explanation": "A detailed explanation of why you chose this classification based on the content"
}}"""
                
                data = {
                    "model": self.classification_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": f"Author: {post['name']}\nPost content: {text}"
                        }
                    ],
                    "temperature": 0.1,
                    "max_tokens": 250
                }
                
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=data,
                    timeout=30
                )
                
                if response.status_code != 200:
                    # Handle rate limits with exponential backoff
                    if "429" in str(response.status_code) or "rate limit" in str(response.text).lower():
                        wait_time = min(60 * (2 ** attempt), 600)  # Cap at 10 minutes
                        print(f"Rate limit hit. Waiting {wait_time} seconds before retry...")
                        time.sleep(wait_time)
                        continue
                    
                    if attempt < max_retries - 1:
                        time.sleep((attempt + 1) * 5)
                        continue
                    
                    return {
                        "author": post['name'],
                        "orientation": "unknown",
                        "true_orientation": self.map_polafil_to_orientation(post['polafil']),
                        "raw_response": f"API Error: {response.status_code}",
                        "explanation": f"API Error: {response.status_code} - {response.text}"
                    }
                
                # Parse the response
                response_data = response.json()
                model_response = response_data['choices'][0]['message']['content'].strip()
                
                # Extract JSON from response
                try:
                    # First try to parse the entire text as JSON
                    parsed_response = json.loads(model_response)
                except:
                    try:
                        # Find JSON-like structure in the text
                        json_start = model_response.find('{')
                        json_end = model_response.rfind('}') + 1
                        if json_start >= 0 and json_end > json_start:
                            json_str = model_response[json_start:json_end]
                            parsed_response = json.loads(json_str)
                        else:
                            # Fallback to text parsing if JSON extraction fails
                            orientation = "unknown"
                            if 'left' in model_response.lower() and 'right' not in model_response.lower():
                                orientation = "left"
                            elif 'right' in model_response.lower() and 'left' not in model_response.lower():
                                orientation = "right"
                            
                            parsed_response = {
                                "orientation": orientation,
                                "explanation": model_response
                            }
                    except:
                        # Fallback to text parsing if JSON extraction fails
                        orientation = "unknown"
                        if 'left' in model_response.lower() and 'right' not in model_response.lower():
                            orientation = "left"
                        elif 'right' in model_response.lower() and 'left' not in model_response.lower():
                            orientation = "right"
                        
                        parsed_response = {
                            "orientation": orientation,
                            "explanation": model_response
                        }
                
                # Get true orientation from the post
                true_orientation = self.map_polafil_to_orientation(post['polafil'])
                
                return {
                    "author": post['name'],
                    "orientation": parsed_response.get("orientation", "unknown").lower(),
                    "true_orientation": true_orientation,
                    "raw_response": model_response,
                    "explanation": parsed_response.get("explanation", "No explanation provided")
                }
                
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep((attempt + 1) * 5)
                    continue
                return {
                    "author": post['name'],
                    "orientation": "unknown",
                    "true_orientation": self.map_polafil_to_orientation(post['polafil']),
                    "raw_response": str(e),
                    "explanation": f"Error during processing: {str(e)}"
                }
    
    @staticmethod
    def map_polafil_to_orientation(polafil):
        """Map political affiliations to orientations"""
        polafil_score = {
            'democrat': -1,
            'republican': 1,
            'liberal': -1,
            'conservative': 1,
            'green': -1,
            'l-fringe': -1,
            'r-fringe': 1,
            'libertarian': 1,
            'independent': 0,
            'centrist': 0,
            'unknown': 0
        }
        
        score = polafil_score.get(polafil.lower(), 0)
        if score < 0:
            return 'left'
        elif score > 0:
            return 'right'
        return 'unknown'
    
    def calculate_metrics(self, classifications):
        """Calculate comprehensive metrics"""
        if not classifications:
            print("No data to calculate metrics")
            return {
                'total_predictions': 0,
                'overall_accuracy': 0,
                'right': {
                    'precision': 0, 
                    'recall': 0, 
                    'f1_score': 0, 
                    'accuracy': 0
                },
                'left': {
                    'precision': 0, 
                    'recall': 0, 
                    'f1_score': 0, 
                    'accuracy': 0
                },
                'unknown': {
                    'precision': 0, 
                    'recall': 0, 
                    'f1_score': 0, 
                    'accuracy': 0
                }
            }
        
        # Initialize confusion matrix
        # Format: [predicted][actual]
        confusion_matrix = {
            'right': {'right': 0, 'left': 0, 'unknown': 0},
            'left': {'right': 0, 'left': 0, 'unknown': 0},
            'unknown': {'right': 0, 'left': 0, 'unknown': 0}
        }
        
        # Fill the confusion matrix
        for clf in classifications:
            pred_orientation = clf['orientation'].lower()
            true_orientation = clf['true_orientation']
            
            # Make sure orientations are valid
            if pred_orientation not in ['right', 'left', 'unknown']:
                pred_orientation = 'unknown'
            if true_orientation not in ['right', 'left', 'unknown']:
                true_orientation = 'unknown'
            
            # Update confusion matrix
            confusion_matrix[pred_orientation][true_orientation] += 1
        
        def safe_divide(n, d):
            return (n / d * 100) if d > 0 else 0
        
        # Calculate metrics for each class
        metrics = {}
        total_correct = 0
        total_samples = len(classifications)
        
        for orientation in ['right', 'left', 'unknown']:
            # True positives: correctly predicted this class
            tp = confusion_matrix[orientation][orientation]
            
            # False positives: predicted this class but was actually another class
            fp = sum(confusion_matrix[orientation].values()) - tp
            
            # False negatives: predicted another class but was actually this class
            fn = sum(row[orientation] for label, row in confusion_matrix.items() if label != orientation)
            
            # True negatives: correctly predicted not this class
            tn = total_samples - tp - fp - fn
            
            # Class totals
            class_total = sum(row[orientation] for row in confusion_matrix.values())
            class_correct = tp
            
            # Update total correct predictions
            total_correct += tp
            
            # Calculate precision, recall, F1, accuracy
            precision = safe_divide(tp, tp + fp)
            recall = safe_divide(tp, tp + fn)
            f1 = safe_divide(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0
            accuracy = safe_divide(class_correct, class_total) if class_total > 0 else 0
            
            metrics[orientation] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'accuracy': accuracy,
                'true_positive': tp,
                'false_positive': fp,
                'true_negative': tn,
                'false_negative': fn,
                'total': class_total
            }
        
        # Calculate overall metrics
        metrics['total_predictions'] = total_samples
        metrics['overall_accuracy'] = safe_divide(total_correct, total_samples)
        
        # Add confusion matrix to metrics for additional analysis
        metrics['confusion_matrix'] = confusion_matrix
        
        return metrics
    
    def test_condition(self, split_posts, strategy_name, post_count, max_users=50, max_posts_per_user=5):
        """
        Test a specific experimental condition
        
        Args:
            split_posts: Dictionary of split user posts
            strategy_name: Name of the post selection strategy
            post_count: Number of posts used to build profiles
            max_users: Maximum number of users to test
            max_posts_per_user: Maximum number of test posts per user
            
        Returns:
            Classification metrics for this condition
        """
        # Load profiles for this condition
        profiles_file = os.path.join(self.profiles_dir, strategy_name, f"posts_{post_count}", "profiles.json")
        
        try:
            with open(profiles_file, 'r', encoding='utf-8') as f:
                profiles = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading profiles: {e}")
            return None
        
        # Results directory for this condition
        results_dir = os.path.join(self.results_dir, strategy_name, f"posts_{post_count}")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # Select users to test (limit to max_users for testing)
        # Only test users who have profiles
        users_to_test = [u for u in split_posts.keys() if u in profiles]
        users_to_test = users_to_test[:max_users] if max_users else users_to_test
        
        print(f"Testing {len(users_to_test)} users with {strategy_name} strategy and {post_count} posts...")
        
        # Test posts for each user
        all_classifications = []
        
        for username in tqdm(users_to_test):
            # Get test posts
            test_posts = split_posts[username]['test']
            
            # Limit test posts per user
            if max_posts_per_user and len(test_posts) > max_posts_per_user:
                test_posts = random.sample(test_posts, max_posts_per_user)
            
            # Get user profile
            user_profile = profiles[username]
            
            # Classify each test post
            for post in test_posts:
                classification = self.classify_post(post, user_profile)
                all_classifications.append(classification)
                
                # API rate limiting
                time.sleep(1)
        
        # Calculate metrics
        metrics = self.calculate_metrics(all_classifications)
        
        # Save results
        results_file = os.path.join(results_dir, "results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "strategy": strategy_name,
                "post_count": post_count,
                "metrics": metrics,
                "classifications": all_classifications
            }, f, indent=2)
        
        print(f"Testing complete for {strategy_name} strategy with {post_count} posts")
        print(f"Overall accuracy: {metrics['overall_accuracy']:.2f}%")
        
        return metrics
    
    def run_full_experiment(self, max_users=50, max_posts_per_user=5):
        """
        Run the full experiment across all conditions
        
        Args:
            max_users: Maximum number of users to process per condition
            max_posts_per_user: Maximum number of test posts per user
            
        Returns:
            Dictionary of results for all conditions
        """
        # Split user posts
        split_posts = self.split_user_posts()
        
        # Generate profiles for all conditions
        print("\n=== GENERATING PROFILES FOR ALL CONDITIONS ===\n")
        
        for strategy in self.selection_strategies:
            for post_count in self.post_counts:
                # Skip conditions that would have too few users
                min_posts_required = post_count + 1  # Need at least one post for testing
                users_with_enough_posts = sum(1 for username, posts in split_posts.items() 
                                             if len(posts['profile']) >= post_count)
                
                if users_with_enough_posts < 10:  # Skip if fewer than 10 valid users
                    print(f"Skipping {strategy.name} with {post_count} posts - too few users have enough posts")
                    continue
                
                # Generate profiles for this condition
                self.generate_profiles_for_condition(split_posts, strategy, post_count, max_users)
        
        # Test all conditions
        print("\n=== TESTING ALL CONDITIONS ===\n")
        
        results = {}
        
        for strategy in self.selection_strategies:
            strategy_results = {}
            
            for post_count in self.post_counts:
                # Skip conditions that would have too few users
                min_posts_required = post_count + 1  # Need at least one post for testing
                users_with_enough_posts = sum(1 for username, posts in split_posts.items() 
                                             if len(posts['profile']) >= post_count)
                
                if users_with_enough_posts < 10:  # Skip if fewer than 10 valid users
                    print(f"Skipping {strategy.name} with {post_count} posts - too few users have enough posts")
                    continue
                
                # Test this condition
                metrics = self.test_condition(split_posts, strategy.name, post_count, max_users, max_posts_per_user)
                
                if metrics:
                    strategy_results[post_count] = metrics
            
            results[strategy.name] = strategy_results
        
        # Save overall results
        overall_results_file = os.path.join(self.output_dir, "overall_results.json")
        with open(overall_results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        # Generate summary visualizations
        self.generate_visualizations(results)
        
        return results
    
    def generate_visualizations(self, results):
        """
        Generate visualizations of the experiment results
        
        Args:
            results: Dictionary of results for all conditions
        """
        # Create figures directory
        figures_dir = os.path.join(self.output_dir, "figures")
        if not os.path.exists(figures_dir):
            os.makedirs(figures_dir)
        
        # Helper function to extract data in plottable format
        def extract_data(metric='overall_accuracy'):
            data = {}
            for strategy, strategy_results in results.items():
                strategy_data = []
                for post_count, metrics in sorted(strategy_results.items()):
                    if metric == 'overall_accuracy':
                        value = metrics['overall_accuracy']
                    else:
                        # For class-specific metrics (e.g., f1_score for 'left')
                        if '.' in metric:
                            class_label, specific_metric = metric.split('.')
                            value = metrics[class_label][specific_metric]
                        else:
                            value = 0  # Default
                    
                    strategy_data.append((post_count, value))
                
                data[strategy] = sorted(strategy_data)
            return data
        
        # Plotting colors and markers
        colors = {
            'random': 'blue',
            'political_signal': 'red',
            'controversial': 'green',
            'recent': 'purple',
            'long_form': 'orange'
        }
        
        markers = {
            'random': 'o',
            'political_signal': 's',
            'controversial': '^',
            'recent': 'x',
            'long_form': 'd'
        }
        
        # 1. Overall accuracy by post count for each strategy
        plt.figure(figsize=(12, 8))
        
        data = extract_data('overall_accuracy')
        
        for strategy, strategy_data in data.items():
            x = [item[0] for item in strategy_data]
            y = [item[1] for item in strategy_data]
            
            plt.plot(x, y, marker=markers.get(strategy, 'o'), linestyle='-', 
                    color=colors.get(strategy, 'blue'), linewidth=2, markersize=8,
                    label=strategy.replace('_', ' ').title())
        
        plt.xlabel('Number of Posts Used for Profile', fontsize=14)
        plt.ylabel('Overall Accuracy (%)', fontsize=14)
        plt.title('Classification Accuracy by Post Count and Selection Strategy', fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(fontsize=12)
        plt.xscale('log')  # Log scale for post count
        plt.xticks(sorted(set(self.post_counts)), sorted(set(self.post_counts)))  # Custom x-ticks
        plt.ylim(min(40, min([min([v[1] for v in d]) for d in data.values()]) - 5), 100)
        
        # Add saturation line for each strategy - line of best fit with logarithmic model
        for strategy, strategy_data in data.items():
            x = np.array([item[0] for item in strategy_data])
            y = np.array([item[1] for item in strategy_data])
            
            if len(x) > 3:  # Need enough points for a meaningful fit
                # Log fit
                log_fit = np.polyfit(np.log(x), y, 1)
                x_fit = np.linspace(min(x), max(self.post_counts) * 1.2, 100)
                y_fit = log_fit[0] * np.log(x_fit) + log_fit[1]
                
                plt.plot(x_fit, y_fit, '--', color=colors.get(strategy, 'blue'), alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'overall_accuracy.png'), dpi=300)
        plt.close()
        
        # 2. F1 scores for each class, strategy, and post count
        for class_label in ['left', 'right']:
            plt.figure(figsize=(12, 8))
            
            data = extract_data(f'{class_label}.f1_score')
            
            for strategy, strategy_data in data.items():
                x = [item[0] for item in strategy_data]
                y = [item[1] for item in strategy_data]
                
                plt.plot(x, y, marker=markers.get(strategy, 'o'), linestyle='-', 
                        color=colors.get(strategy, 'blue'), linewidth=2, markersize=8,
                        label=strategy.replace('_', ' ').title())
            
            plt.xlabel('Number of Posts Used for Profile', fontsize=14)
            plt.ylabel(f'F1 Score for {class_label.upper()} (%)', fontsize=14)
            plt.title(f'F1 Score for {class_label.upper()} by Post Count and Selection Strategy', fontsize=16)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.legend(fontsize=12)
            plt.xscale('log')  # Log scale for post count
            plt.xticks(sorted(set(self.post_counts)), sorted(set(self.post_counts)))  # Custom x-ticks
            plt.ylim(min(30, min([min([v[1] for v in d]) for d in data.values()]) - 5), 100)
            
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, f'f1_score_{class_label}.png'), dpi=300)
            plt.close()
        
        # 3. Bar chart of optimal post count for each strategy
        optimal_counts = {}
        optimal_accuracies = {}
        
        for strategy, strategy_results in results.items():
            if strategy_results:  # Skip empty results
                best_count = max(strategy_results.items(), key=lambda x: x[1]['overall_accuracy'])
                optimal_counts[strategy] = best_count[0]
                optimal_accuracies[strategy] = best_count[1]['overall_accuracy']
        
        plt.figure(figsize=(12, 6))
        
        strategies = list(optimal_counts.keys())
        counts = [optimal_counts[s] for s in strategies]
        accuracies = [optimal_accuracies[s] for s in strategies]
        
        # Sort by accuracy
        sort_idx = np.argsort(accuracies)[::-1]
        strategies = [strategies[i] for i in sort_idx]
        counts = [counts[i] for i in sort_idx]
        accuracies = [accuracies[i] for i in sort_idx]
        
        # Bar chart
        bars = plt.bar(strategies, counts, color=[colors.get(s, 'blue') for s in strategies])
        
        # Annotate bars with accuracy
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f"{acc:.1f}%", ha='center', va='bottom', fontsize=12)
        
        plt.xlabel('Selection Strategy', fontsize=14)
        plt.ylabel('Optimal Post Count', fontsize=14)
        plt.title('Optimal Post Count for Each Selection Strategy', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'optimal_counts.png'), dpi=300)
        plt.close()
        
        # 4. Heatmap of accuracy by strategy and post count
        # Create a pandas DataFrame for easier heatmap creation
        data = []
        
        for strategy, strategy_results in results.items():
            for post_count, metrics in strategy_results.items():
                data.append({
                    'Strategy': strategy.replace('_', ' ').title(),
                    'Post Count': post_count,
                    'Accuracy': metrics['overall_accuracy']
                })
        
        if data:
            df = pd.DataFrame(data)
            pivot = df.pivot(index='Strategy', columns='Post Count', values='Accuracy')
            
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlGnBu', linewidths=0.5, cbar_kws={'label': 'Accuracy (%)'})
            plt.title('Classification Accuracy by Strategy and Post Count', fontsize=16)
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, 'accuracy_heatmap.png'), dpi=300)
            plt.close()
        
        print(f"Visualizations saved to {figures_dir}")

# Function to run an abbreviated version of the experiment with fewer conditions
def run_quick_experiment(data_file, output_dir, profile_model="google/gemini-2.0-flash-001", classification_model="anthropic/claude-3.7-sonnet"):
    """
    Run a quick version of the experiment with fewer conditions
    
    Args:
        data_file: Path to the data file
        output_dir: Directory to save results
        model_name: LLM model to use
        
    Returns:
        Dictionary of results
    """
    # Initialize experiment with reduced parameters
    experiment = ContextOptimizationExperiment(data_file, output_dir, profile_model=profile_model, classification_model=classification_model)
    
    # Use fewer post counts
    experiment.post_counts = [1, 5, 15]
    
    # Use fewer selection strategies
    experiment.selection_strategies = [
        RandomSelection(),
        PoliticalSignalSelection()
    ]
    
    # Run with fewer users
    return experiment.run_full_experiment(max_users=10, max_posts_per_user=2)

# Main function
def main():
    # Load environment variables
    load_dotenv()
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Context Optimization Experiment for Political Stance Classification')
    parser.add_argument('--data_file', type=str, default='filtered_posts_no_unknown.json', 
                        help='Path to the data file')
    parser.add_argument('--output_dir', type=str, default='context_experiment_results',
                        help='Directory to save results')
    parser.add_argument('--profile_model', type=str, default='google/gemini-2.0-flash-001', 
                        help='LLM model to use for generating user profiles')
    parser.add_argument('--classification_model', type=str, default='anthropic/claude-3.7-sonnet', 
                        help='LLM model to use for classifying posts')
    parser.add_argument('--quick', action='store_true',
                        help='Run a quick version of the experiment with fewer conditions')
    parser.add_argument('--max_users', type=int, default=50,
                        help='Maximum number of users to process per condition')
    parser.add_argument('--max_posts_per_user', type=int, default=5,
                        help='Maximum number of test posts per user')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # Run experiment
    if args.quick:
        print("Running quick experiment with fewer conditions")
        run_quick_experiment(args.data_file, args.output_dir, profile_model=args.profile_model, classification_model=args.classification_model)
    else:
        # Initialize experiment
        experiment = ContextOptimizationExperiment(args.data_file, args.output_dir, profile_model=args.profile_model, classification_model=args.classification_model)
        
        # Run full experiment
        experiment.run_full_experiment(max_users=args.max_users, max_posts_per_user=args.max_posts_per_user)
    
    print("Experiment complete!")

if __name__ == "__main__":
    main()