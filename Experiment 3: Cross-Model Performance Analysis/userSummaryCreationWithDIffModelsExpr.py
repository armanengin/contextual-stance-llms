from dotenv import load_dotenv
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
import seaborn as sns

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

class LLMComparisonExperiment:
    """
    Experiment to compare different LLMs for political stance classification
    using a fixed post selection strategy and post count
    """
    
    def __init__(self, data_file, output_dir):
        # Get API key from environment variables
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("API key not found. Make sure OPENROUTER_API_KEY is set in your .env file.")
        
        # Fixed parameters for the experiment
        self.strategy = PoliticalSignalSelection()
        self.post_count = 50
        
        # Models to test (using OpenRouter compatible model identifiers)
        self.models_to_test = {
            # For profile generation
            "profile_models": [
                "meta-llama/llama-3.1-70b-instruct",
                "mistralai/mistral-small-24b-instruct-2501",
                "google/gemini-2.0-flash-001",
                "anthropic/claude-3.7-sonnet",
                "qwen/qwen-2.5-72b-instruct",
                "x-ai/grok-2-1212",
                "openai/gpt-4o-mini"
            ],
            # For classification
            "classification_models": [
                "meta-llama/llama-3.1-70b-instruct",
                "mistralai/mistral-small-24b-instruct-2501",
                "google/gemini-2.0-flash-001",
                "anthropic/claude-3.7-sonnet",
                "qwen/qwen-2.5-72b-instruct",
                "x-ai/grok-2-1212",
                "openai/gpt-4o-mini"
            ]
        }
        
        # API setup
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost:5000",
        }
        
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
        # Main directories
        self.profiles_dir = os.path.join(self.output_dir, "profiles")
        self.results_dir = os.path.join(self.output_dir, "results")
        
        if not os.path.exists(self.profiles_dir):
            os.makedirs(self.profiles_dir)
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
        
        # Create subdirectories for each model combination
        for profile_model in self.models_to_test["profile_models"]:
            model_name = profile_model.split('/')[-1]
            profile_dir = os.path.join(self.profiles_dir, model_name)
            if not os.path.exists(profile_dir):
                os.makedirs(profile_dir)
            
            for classification_model in self.models_to_test["classification_models"]:
                clf_model_name = classification_model.split('/')[-1]
                results_dir = os.path.join(self.results_dir, f"{model_name}_to_{clf_model_name}")
                if not os.path.exists(results_dir):
                    os.makedirs(results_dir)
    
    # Reuse existing methods for cleaning text and splitting posts
    def clean_text(self, text):
        """Clean HTML tags and other artifacts from text"""
        import re
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'http\S+|www.\S+', '', text)
        return ' '.join(text.split())
    
    def split_user_posts(self, test_percentage=0.3):
        """Split posts into profile-building set and test set for each user"""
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
            if len(posts) >= max(self.post_count + 1, 3):  # Need at least post_count for profile + 1 for testing
                # Shuffle posts for random splitting
                random.shuffle(posts)
                
                # Calculate split point
                test_size = max(1, int(len(posts) * test_percentage))
                
                # Split posts
                split_posts[user] = {
                    'profile': posts[:-test_size],
                    'test': posts[-test_size:]
                }
        
        print(f"Split posts for {len(split_posts)} users with enough posts for the experiment")
        return split_posts
    
    def generate_user_profile(self, username, posts, model, max_retries=3):
        """Generate a user profile based on their posts using the specified model"""
        # Reuse existing implementation but use the provided model parameter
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
                    "model": model,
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
                
                # Process response (similar to original code)
                # ... [error handling, JSON parsing, etc.]
                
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
                        "context_notes": f"Error generating profile: {response.text}",
                        "model_used": model
                    }
                
                # Parse the response
                response_data = response.json()
                profile_text = response_data['choices'][0]['message']['content'].strip()
                
                # Extract JSON from response (with error handling)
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
                            "context_notes": "Error parsing profile JSON",
                            "model_used": model
                        }
                
                # Ensure all required fields are present (similar to original)
                profile_json["username"] = username
                # ... [add other default fields]
                
                # Add metadata about the model used
                profile_json["model_used"] = model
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
                        "context_notes": f"Error during processing: {str(e)}",
                        "model_used": model
                    }
    
    def generate_profiles_with_model(self, split_posts, model, max_users=100):
        """Generate profiles for users using a specific model"""
        # Get model name for directories
        model_name = model.split('/')[-1]
        model_dir = os.path.join(self.profiles_dir, model_name)
        
        # Generate profiles
        profiles = {}
        
        # Process users (limit to max_users for testing)
        users_to_process = list(split_posts.keys())[:max_users] if max_users else list(split_posts.keys())
        
        print(f"Generating profiles for {len(users_to_process)} users using {model} with {self.post_count} posts...")
        
        for username in tqdm(users_to_process):
            # Get profile-building posts
            all_profile_posts = split_posts[username]['profile']
            
            # Skip if not enough posts
            if len(all_profile_posts) < self.post_count:
                continue
            
            # Select posts using the fixed strategy
            selected_posts = self.strategy.select_posts(all_profile_posts, self.post_count)
            
            # Generate profile with the specified model
            profile = self.generate_user_profile(username, selected_posts, model)
            profiles[username] = profile
            
            # API rate limiting
            time.sleep(2)
        
        # Save profiles to file
        profiles_file = os.path.join(model_dir, "profiles.json")
        with open(profiles_file, 'w', encoding='utf-8') as f:
            json.dump(profiles, f, indent=2)
        
        print(f"Generated {len(profiles)} profiles using {model}")
        return profiles
    
    def classify_post(self, post, user_profile, model, max_retries=3):
        """Classify a post with user profile context using the specified model"""
        # Similar to the original implementation but use the provided model
        # ... [implement classification similar to original but with model parameter]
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
                    "model": model,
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
                
                # Process response (similar to original)
                # ... [handle errors, parse JSON response, etc.]
                
                if response.status_code != 200:
                    # Handle rate limits
                    if "429" in str(response.status_code) or "rate limit" in str(response.text).lower():
                        wait_time = min(60 * (2 ** attempt), 600)
                        print(f"Rate limit hit. Waiting {wait_time} seconds before retry...")
                        time.sleep(wait_time)
                        continue
                    
                    # Handle other errors
                    if attempt < max_retries - 1:
                        time.sleep((attempt + 1) * 5)
                        continue
                    
                    return {
                        "author": post['name'],
                        "orientation": "unknown",
                        "true_orientation": self.map_polafil_to_orientation(post['polafil']),
                        "raw_response": f"API Error: {response.status_code}",
                        "explanation": f"API Error: {response.status_code} - {response.text}",
                        "profile_model": user_profile.get("model_used", "unknown"),
                        "classification_model": model
                    }
                
                # Parse the response
                response_data = response.json()
                model_response = response_data['choices'][0]['message']['content'].strip()
                
                # Extract JSON from response with fallbacks
                try:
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
                        # Fallback to text parsing as last resort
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
                
                # Add information about which models were used
                return {
                    "author": post['name'],
                    "orientation": parsed_response.get("orientation", "unknown").lower(),
                    "true_orientation": true_orientation,
                    "raw_response": model_response,
                    "explanation": parsed_response.get("explanation", "No explanation provided"),
                    "profile_model": user_profile.get("model_used", "unknown"),
                    "classification_model": model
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
                    "explanation": f"Error during processing: {str(e)}",
                    "profile_model": user_profile.get("model_used", "unknown"),
                    "classification_model": model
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
        """Calculate comprehensive metrics - mostly reuse original code"""
        # ... [reuse the original metrics calculation code]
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
        
        # Calculate metrics for each class
        metrics = {}
        total_correct = 0
        total_samples = len(classifications)
        
        # Store model information
        profile_model = classifications[0]['profile_model'] if classifications else "unknown"
        classification_model = classifications[0]['classification_model'] if classifications else "unknown"
        
        metrics['profile_model'] = profile_model
        metrics['classification_model'] = classification_model
        
        # Calculation of precision, recall, F1 scores, etc.
        # ... [implement like in the original code]
        
        def safe_divide(n, d):
            return (n / d * 100) if d > 0 else 0
        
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
    
    def test_model_combination(self, split_posts, profile_model, classification_model, max_users=50, max_posts_per_user=5, test_posts_by_user=None):
        """Test a specific model combination"""
        # Get model names for directories
        profile_model_name = profile_model.split('/')[-1]
        clf_model_name = classification_model.split('/')[-1]
        
        # Load profiles for the profile model
        profiles_file = os.path.join(self.profiles_dir, profile_model_name, "profiles.json")
        
        try:
            with open(profiles_file, 'r', encoding='utf-8') as f:
                profiles = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading profiles for {profile_model_name}: {e}")
            return None
        
        # Results directory for this combination
        results_dir = os.path.join(self.results_dir, f"{profile_model_name}_to_{clf_model_name}")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # Select users to test (only those who have profiles)
        users_to_test = [u for u in split_posts.keys() if u in profiles]
        users_to_test = users_to_test[:max_users] if max_users else users_to_test
        
        print(f"Testing {len(users_to_test)} users with {profile_model_name} profiles and {clf_model_name} classification...")
        
        # Test posts for each user
        all_classifications = []
        
        for username in tqdm(users_to_test):
            # Get test posts - either from saved test posts or from split_posts
            if test_posts_by_user and username in test_posts_by_user:
                test_posts = test_posts_by_user[username]
            else:
                # Fall back to the original method if saved test posts aren't available
                test_posts = split_posts[username]['test']
                if max_posts_per_user and len(test_posts) > max_posts_per_user:
                    # Use a fixed random seed for reproducibility
                    random.seed(42)
                    test_posts = random.sample(test_posts, max_posts_per_user)
                    random.seed()  # Reset the random seed
            
            # Get user profile
            user_profile = profiles[username]
            
            # Classify each test post
            for post in test_posts:
                classification = self.classify_post(post, user_profile, classification_model)
                all_classifications.append(classification)
                
                # API rate limiting
                time.sleep(1)
        
        # Calculate metrics
        metrics = self.calculate_metrics(all_classifications)
        
        # Save results
        results_file = os.path.join(results_dir, "results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "profile_model": profile_model,
                "classification_model": classification_model,
                "metrics": metrics,
                "classifications": all_classifications
            }, f, indent=2)
        
        print(f"Testing complete for {profile_model_name} + {clf_model_name}")
        print(f"Overall accuracy: {metrics['overall_accuracy']:.2f}%")
        
        return metrics

    def load_saved_experiment_data(self, experiment_dir):
        """
        Load saved experiment data (test posts, profiles) for re-running partial experiments
        
        Args:
            experiment_dir: Directory with saved experiment data
            
        Returns:
            Dictionary with saved experiment data
        """
        saved_data = {}
        
        # Try to load test posts
        test_posts_file = os.path.join(experiment_dir, "test_posts.json")
        try:
            with open(test_posts_file, 'r', encoding='utf-8') as f:
                saved_data['test_posts'] = json.load(f)
            print(f"Loaded {len(saved_data['test_posts'])} saved test posts from {test_posts_file}")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"No saved test posts found: {e}")
            saved_data['test_posts'] = None
        
        # Try to load profiles for each model
        saved_data['profiles'] = {}
        profiles_dir = os.path.join(experiment_dir, "profiles")
        if os.path.exists(profiles_dir):
            for model_dir in os.listdir(profiles_dir):
                model_profiles_file = os.path.join(profiles_dir, model_dir, "profiles.json")
                try:
                    with open(model_profiles_file, 'r', encoding='utf-8') as f:
                        saved_data['profiles'][model_dir] = json.load(f)
                    print(f"Loaded profiles for {model_dir}")
                except (FileNotFoundError, json.JSONDecodeError) as e:
                    print(f"Error loading profiles for {model_dir}: {e}")
        
        return saved_data
    
    def run_experiment(self, max_users=50, max_posts_per_user=5):
        """Run the full experiment comparing all model combinations"""
        # Split user posts
        split_posts = self.split_user_posts()

        # Save the test posts for reproducibility
        test_posts_by_user = {}
        for username, posts_split in split_posts.items():
            test_posts = posts_split['test']
            # Limit test posts per user
            if max_posts_per_user and len(test_posts) > max_posts_per_user:
                # Use a fixed random seed for reproducibility
                random.seed(42)
                selected_test_posts = random.sample(test_posts, max_posts_per_user)
                random.seed()  # Reset the random seed
            else:
                selected_test_posts = test_posts
            
            test_posts_by_user[username] = selected_test_posts
        
        # Save the test posts
        test_posts_file = os.path.join(self.output_dir, "test_posts.json")
        with open(test_posts_file, 'w', encoding='utf-8') as f:
            json.dump(test_posts_by_user, f, indent=2)
        
        print(f"Saved test posts for {len(test_posts_by_user)} users to {test_posts_file}")
        
        # Generate profiles with each profile model
        print("\n=== GENERATING PROFILES WITH DIFFERENT MODELS ===\n")
        
        for profile_model in self.models_to_test["profile_models"]:
            model_name = profile_model.split('/')[-1]
            print(f"\nGenerating profiles with {model_name}...")
            
            # Generate profiles for this model
            self.generate_profiles_with_model(split_posts, profile_model, max_users)
        
        # Test all model combinations
        print("\n=== TESTING ALL MODEL COMBINATIONS ===\n")
        
        results = {}
        
        for profile_model in self.models_to_test["profile_models"]:
            profile_model_name = profile_model.split('/')[-1]
            model_results = {}
            
            for classification_model in self.models_to_test["classification_models"]:
                clf_model_name = classification_model.split('/')[-1]
                
                print(f"\nTesting {profile_model_name} profiles with {clf_model_name} classifier...")
                
                # Test this combination
                metrics = self.test_model_combination(
                    split_posts, profile_model, classification_model, 
                    max_users, max_posts_per_user
                )
                
                if metrics:
                    model_results[clf_model_name] = metrics
            
            results[profile_model_name] = model_results
        
        # Save overall results
        overall_results_file = os.path.join(self.output_dir, "overall_results.json")
        with open(overall_results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        # Generate visualizations
        self.generate_visualizations(results)
        
        return results
    
    def generate_visualizations(self, results):
        """Generate visualizations of the experiment results"""
        # Create figures directory
        figures_dir = os.path.join(self.output_dir, "figures")
        if not os.path.exists(figures_dir):
            os.makedirs(figures_dir)
        
        # 1. Bar chart of overall accuracy by model combination
        plt.figure(figsize=(14, 10))
        
        # Extract data for plotting
        model_combinations = []
        accuracies = []
        
        for profile_model, cls_results in results.items():
            for cls_model, metrics in cls_results.items():
                model_combo = f"{profile_model} + {cls_model}"
                model_combinations.append(model_combo)
                accuracies.append(metrics['overall_accuracy'])
        
        # Sort by accuracy
        sorted_indices = np.argsort(accuracies)[::-1]  # Descending order
        sorted_combos = [model_combinations[i] for i in sorted_indices]
        sorted_accs = [accuracies[i] for i in sorted_indices]
        
        # Plot
        plt.figure(figsize=(14, 8))
        bars = plt.barh(sorted_combos, sorted_accs, color='skyblue')
        
        # Add accuracy values
        for i, (bar, acc) in enumerate(zip(bars, sorted_accs)):
            plt.text(acc + 0.5, bar.get_y() + bar.get_height()/2, f"{acc:.1f}%", 
                     va='center', fontsize=10)
        
        plt.xlabel('Accuracy (%)', fontsize=12)
        plt.ylabel('Model Combination (Profile + Classification)', fontsize=12)
        plt.title('Overall Classification Accuracy by Model Combination', fontsize=14)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        plt.savefig(os.path.join(figures_dir, 'model_accuracy_comparison.png'), dpi=300)
        plt.close()
        
        # 2. Heatmap of model performance
        plt.figure(figsize=(12, 10))
        
        # Prepare data for heatmap
        profile_models = list(results.keys())
        classification_models = list(results[profile_models[0]].keys())
        
        accuracy_matrix = np.zeros((len(profile_models), len(classification_models)))
        
        for i, profile_model in enumerate(profile_models):
            for j, cls_model in enumerate(classification_models):
                accuracy_matrix[i, j] = results[profile_model][cls_model]['overall_accuracy']
        
        # Create heatmap
        sns.heatmap(accuracy_matrix, annot=True, fmt='.1f', cmap='YlGnBu',
                   xticklabels=classification_models, yticklabels=profile_models, 
                   linewidths=0.5, cbar_kws={'label': 'Accuracy (%)'})
        
        plt.xlabel('Classification Model', fontsize=12)
        plt.ylabel('Profile Generation Model', fontsize=12)
        plt.title('Classification Accuracy Heatmap by Model Combination', fontsize=14)
        plt.tight_layout()
        
        plt.savefig(os.path.join(figures_dir, 'model_accuracy_heatmap.png'), dpi=300)
        plt.close()
        
        # 3. F1 scores for left vs. right across models
        # Create a grouped bar chart
        plt.figure(figsize=(14, 10))
        
        # Prepare data
        f1_data = {'left': [], 'right': []}
        model_labels = []
        
        for profile_model, cls_results in results.items():
            for cls_model, metrics in cls_results.items():
                model_combo = f"{profile_model}\n+ {cls_model}"
                model_labels.append(model_combo)
                f1_data['left'].append(metrics['left']['f1_score'])
                f1_data['right'].append(metrics['right']['f1_score'])
        
        # Sort by average F1 score
        avg_f1 = [(f1_data['left'][i] + f1_data['right'][i])/2 for i in range(len(model_labels))]
        sorted_indices = np.argsort(avg_f1)[::-1]
        
        model_labels = [model_labels[i] for i in sorted_indices]
        f1_left = [f1_data['left'][i] for i in sorted_indices]
        f1_right = [f1_data['right'][i] for i in sorted_indices]
        
        # Plot
        x = np.arange(len(model_labels))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(14, 10))
        rects1 = ax.bar(x - width/2, f1_left, width, label='Left F1', color='blue', alpha=0.7)
        rects2 = ax.bar(x + width/2, f1_right, width, label='Right F1', color='red', alpha=0.7)
        
        ax.set_xlabel('Model Combination', fontsize=12)
        ax.set_ylabel('F1 Score (%)', fontsize=12)
        ax.set_title('F1 Scores for Left vs. Right by Model Combination', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, rotation=90)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, 'f1_score_comparison.png'), dpi=300)
        plt.close()
        
        print(f"Visualizations saved to {figures_dir}")

# Function to run the experiment
def run_llm_comparison_experiment(data_file, output_dir, max_users=50, max_posts_per_user=5):
    """
    Run the LLM comparison experiment
    
    Args:
        data_file: Path to the data file
        output_dir: Directory to save results
        max_users: Maximum number of users to process
        max_posts_per_user: Maximum number of test posts per user
    """
    # Create and run the experiment
    experiment = LLMComparisonExperiment(data_file, output_dir)
    return experiment.run_experiment(max_users=max_users, max_posts_per_user=max_posts_per_user)

# Main function
def main():
    # Load environment variables
    load_dotenv()
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='LLM Comparison Experiment for Political Stance Classification')
    parser.add_argument('--data_file', type=str, default='filtered_posts_no_unknown.json', 
                        help='Path to the data file')
    parser.add_argument('--output_dir', type=str, default='llm_comparison_results',
                        help='Directory to save results')
    parser.add_argument('--max_users', type=int, default=50,
                        help='Maximum number of users to process')
    parser.add_argument('--max_posts_per_user', type=int, default=5,
                        help='Maximum number of test posts per user')
    parser.add_argument('--reuse_saved_data', action='store_true',
                        help='Reuse saved test posts and profiles from previous run')
    parser.add_argument('--skip_profile_generation', action='store_true',
                        help='Skip profile generation and only run classification (requires --reuse_saved_data)')
    parser.add_argument('--profile_models', nargs='+', 
                        help='Specific profile models to test (use model names without provider)')
    parser.add_argument('--classification_models', nargs='+',
                        help='Specific classification models to test (use model names without provider)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # Create and initialize experiment
    experiment = LLMComparisonExperiment(args.data_file, args.output_dir)
    
    # Filter models if specified
    if args.profile_models:
        experiment.models_to_test["profile_models"] = [
            model for model in experiment.models_to_test["profile_models"] 
            if any(profile_model in model for profile_model in args.profile_models)
        ]
    if args.classification_models:
        experiment.models_to_test["classification_models"] = [
            model for model in experiment.models_to_test["classification_models"] 
            if any(clf_model in model for clf_model in args.classification_models)
        ]
    
    # Run experiment with or without saved data
    if args.reuse_saved_data:
        saved_data = experiment.load_saved_experiment_data(args.output_dir)
        if args.skip_profile_generation and saved_data['profiles']:
            # Skip profile generation, only run classification
            split_posts = experiment.split_user_posts()
            results = {}
            
            for profile_model in experiment.models_to_test["profile_models"]:
                profile_model_name = profile_model.split('/')[-1]
                if profile_model_name not in saved_data['profiles']:
                    print(f"No saved profiles for {profile_model_name}, skipping...")
                    continue
                
                model_results = {}
                for classification_model in experiment.models_to_test["classification_models"]:
                    clf_model_name = classification_model.split('/')[-1]
                    print(f"\nTesting {profile_model_name} profiles with {clf_model_name} classifier...")
                    
                    metrics = experiment.test_model_combination(
                        split_posts, profile_model, classification_model, 
                        args.max_users, args.max_posts_per_user, 
                        test_posts_by_user=saved_data['test_posts']
                    )
                    
                    if metrics:
                        model_results[clf_model_name] = metrics
                
                results[profile_model_name] = model_results
            
            # Save overall results
            overall_results_file = os.path.join(args.output_dir, "overall_results.json")
            with open(overall_results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
            
            # Generate visualizations
            experiment.generate_visualizations(results)
        else:
            # Run the full experiment but reuse saved test posts
            experiment.run_experiment(
                max_users=args.max_users, 
                max_posts_per_user=args.max_posts_per_user,
                saved_test_posts=saved_data.get('test_posts')
            )
    else:
        # Run the full experiment from scratch
        experiment.run_experiment(
            max_users=args.max_users, 
            max_posts_per_user=args.max_posts_per_user
        )
    
    print("Experiment complete!")

if __name__ == "__main__":
    main()