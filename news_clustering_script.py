#!/usr/bin/env python3
"""
Fixed News Clustering Script
Compatible with standalone Python environments
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Basic imports
import re
import os
import pickle
from collections import Counter

# Machine Learning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# Try to import optional libraries
try:
    import kagglehub
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    print("kagglehub not available - will use sample data")

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    print("wordcloud not available - skipping word clouds")

try:
    import spacy
    SPACY_AVAILABLE = True
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        SPACY_AVAILABLE = False
        print("spaCy model not found - using basic preprocessing")
except ImportError:
    SPACY_AVAILABLE = False
    print("spaCy not available - using basic preprocessing")

try:
    import nltk
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except:
    NLTK_AVAILABLE = False
    print("NLTK not available - using basic stopwords")

class NewsClusteringPipeline:
    """Fixed News Clustering Pipeline for standalone Python"""
    
    def __init__(self, sample_size=180000, random_state=42):
        self.sample_size = sample_size
        self.random_state = random_state
        self.df = None
        self.df_processed = None
        self.vectorizer = None
        self.X = None
        self.models = {}
        self.cluster_results = {}
        self.nlp = None
        
        # Set up basic stopwords
        if NLTK_AVAILABLE:
            try:
                self.stop_words = set(stopwords.words('english'))
            except:
                self.stop_words = self._get_basic_stopwords()
        else:
            self.stop_words = self._get_basic_stopwords()
    
    def _get_basic_stopwords(self):
        """Basic stopwords if NLTK not available"""
        return {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 
            'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 
            'would', 'could', 'should', 'may', 'might', 'must', 'shall', 
            'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 
            'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
        }
    
    def load_data(self, kaggle_dataset="rmisra/news-category-dataset"):
        """Load data from Kaggle or create sample data"""
        if not KAGGLE_AVAILABLE:
            print("Kaggle not available. Creating sample data...")
            return self._create_sample_data()
        
        try:
            # Download latest version
            path = kagglehub.dataset_download(kaggle_dataset)
            print(f"Path to dataset files: {path}")
            
            json_files = [f for f in os.listdir(path) if f.endswith('.json')]
            if not json_files:
                print("No JSON files found. Creating sample data...")
                return self._create_sample_data()
            
            file_path = os.path.join(path, json_files[0])
            print(f"Loading JSON file: {json_files[0]}")
            
            # Read JSON Lines format
            self.df = pd.read_json(file_path, lines=True)
            
            # Sample data for efficiency
            if len(self.df) > self.sample_size:
                self.df = self.df.sample(n=self.sample_size, random_state=self.random_state)
            
            print(f"Dataset shape: {self.df.shape}")
            print(f"Columns: {self.df.columns.tolist()}")
            
            return self.df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Creating sample data...")
            return self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample news data for testing"""
        categories = ['TECH', 'BUSINESS', 'SPORTS', 'POLITICS', 'ENTERTAINMENT', 'HEALTH']
        
        sample_data = {
            'headline': [],
            'short_description': [],
            'category': []
        }
        
        # Tech news templates
        tech_templates = [
            ("Apple unveils new {tech} technology", "Revolutionary {tech} transforms user experience"),
            ("Google announces breakthrough in {tech}", "Major advancement in {tech} development"),
            ("Microsoft acquires {company} firm", "Strategic acquisition strengthens {tech} offerings"),
            ("Tesla releases new {tech} features", "{tech} technology reaches new milestones"),
            ("Meta develops advanced {tech} system", "Cutting-edge {tech} promises innovation"),
            ("Amazon launches {tech} service", "Cloud-based {tech} revolutionizes industry"),
            ("OpenAI introduces new {tech} model", "Artificial intelligence breakthrough in {tech}"),
            ("Nvidia unveils {tech} processors", "Next-generation hardware for {tech} applications")
        ]
        
        tech_terms = ["AI", "quantum computing", "cloud computing", "autonomous driving", 
                     "virtual reality", "machine learning", "blockchain", "IoT"]
        
        # Business news templates  
        business_templates = [
            ("Stock market reaches record {metric}", "Financial markets respond to {factor}"),
            ("Federal Reserve adjusts {policy}", "Central bank implements new {policy} measures"),
            ("Major merger announced in {sector}", "{sector} consolidation creates industry leader"),
            ("{metric} rates show surprising {trend}", "Economic data shows {trend} in {metric}"),
            ("Unemployment {trend} to new level", "Job market demonstrates {trend} performance"),
            ("Oil prices {trend} amid {factor}", "Energy sector responds to global {factor}"),
            ("GDP growth exceeds expectations", "Economic expansion shows strong momentum"),
            ("Inflation concerns drive policy changes", "Monetary policy adjusts to price pressures")
        ]
        
        business_terms = {
            "metric": ["inflation", "interest", "GDP", "employment"],
            "policy": ["interest rates", "monetary policy", "fiscal policy", "trade policy"], 
            "sector": ["banking", "technology", "healthcare", "energy"],
            "trend": ["decline", "increase", "improvement", "growth"],
            "factor": ["economic indicators", "global events", "policy changes", "market conditions"]
        }
        
        # Generate varied samples
        np.random.seed(self.random_state)
        
        # Tech articles
        for i in range(min(2500, self.sample_size // 2)):
            template = np.random.choice(tech_templates)
            tech_term = np.random.choice(tech_terms)
            company = np.random.choice(["startup", "cloud", "software", "hardware"])
            
            headline = template[0].format(tech=tech_term, company=company)
            description = template[1].format(tech=tech_term, company=company)
            
            sample_data['headline'].append(headline)
            sample_data['short_description'].append(description)
            sample_data['category'].append('TECH')
        
        # Business articles
        for i in range(min(2500, self.sample_size - len(sample_data['headline']))):
            template = np.random.choice(business_templates)
            
            # Fill in template variables
            filled_headline = template[0]
            filled_description = template[1]
            
            for key, values in business_terms.items():
                if f"{{{key}}}" in filled_headline:
                    value = np.random.choice(values)
                    filled_headline = filled_headline.replace(f"{{{key}}}", value)
                    filled_description = filled_description.replace(f"{{{key}}}", value)
            
            sample_data['headline'].append(filled_headline)
            sample_data['short_description'].append(filled_description)
            sample_data['category'].append('BUSINESS')
        
        self.df = pd.DataFrame(sample_data)
        print(f"Sample data created: {self.df.shape}")
        return self.df
    
    def basic_eda(self):
        """Perform basic exploratory data analysis"""
        if self.df is None:
            print("No data loaded!")
            return
        
        print("="*50)
        print("BASIC DATA EXPLORATION")
        print("="*50)
        
        # Basic info
        print(f"Dataset Shape: {self.df.shape}")
        print(f"\nData Types:")
        print(self.df.dtypes)
        print(f"\nMissing Values:")
        print(self.df.isnull().sum())
        
        # Display sample
        print(f"\nFirst 3 rows:")
        for i in range(min(3, len(self.df))):
            print(f"Row {i+1}:")
            for col in self.df.columns:
                print(f"  {col}: {self.df.iloc[i][col]}")
            print()
        
        # Category distribution
        if 'category' in self.df.columns:
            print(f"\nCategory distribution:")
            print(self.df['category'].value_counts().head(10))
        
        # Create and save plots
        self._create_eda_plots()
    
    def _create_eda_plots(self):
        """Create EDA plots and save them"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Basic Data Exploration', fontsize=16)
            
            # 1. Category distribution
            if 'category' in self.df.columns:
                top_categories = self.df['category'].value_counts().head(10)
                axes[0,0].bar(range(len(top_categories)), top_categories.values)
                axes[0,0].set_xticks(range(len(top_categories)))
                axes[0,0].set_xticklabels(top_categories.index, rotation=45, ha='right')
                axes[0,0].set_title('Top 10 Categories')
                axes[0,0].set_ylabel('Count')
            
            # 2. Text length distribution
            if 'headline' in self.df.columns:
                headline_lengths = self.df['headline'].str.len()
                axes[0,1].hist(headline_lengths, bins=30, alpha=0.7, color='skyblue')
                axes[0,1].set_title('Headline Length Distribution')
                axes[0,1].set_xlabel('Character Length')
                axes[0,1].set_ylabel('Frequency')
            
            # 3. Missing values check
            missing_count = self.df.isnull().sum().sum()
            axes[1,0].text(0.5, 0.5, f'Missing Values:\n{missing_count} total', 
                          ha='center', va='center', transform=axes[1,0].transAxes, fontsize=12)
            axes[1,0].set_title('Missing Values Summary')
            axes[1,0].axis('off')
            
            # 4. Data summary
            axes[1,1].text(0.1, 0.7, f'Total Articles: {len(self.df)}', transform=axes[1,1].transAxes)
            axes[1,1].text(0.1, 0.5, f'Columns: {len(self.df.columns)}', transform=axes[1,1].transAxes)
            if 'category' in self.df.columns:
                axes[1,1].text(0.1, 0.3, f'Categories: {self.df["category"].nunique()}', transform=axes[1,1].transAxes)
            axes[1,1].set_title('Dataset Summary')
            axes[1,1].axis('off')
            
            plt.tight_layout()
            plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
            print("EDA plots saved as 'eda_plots.png'")
            plt.close()
            
        except Exception as e:
            print(f"Error creating EDA plots: {e}")
    
    def preprocess_text(self, use_spacy=None):
        """Preprocess text data"""
        print("="*50)
        print("TEXT PREPROCESSING")
        print("="*50)
        
        if self.df is None:
            print("No data loaded!")
            return None
        
        self.df_processed = self.df.copy()
        
        # Use spaCy if available and requested
        if use_spacy is None:
            use_spacy = SPACY_AVAILABLE
        elif use_spacy and not SPACY_AVAILABLE:
            print("spaCy not available, using basic preprocessing")
            use_spacy = False
        
        # Basic text cleaning
        if 'headline' in self.df_processed.columns:
            self.df_processed['headline'] = self.df_processed['headline'].fillna('').apply(self._clean_text)
        
        if 'short_description' in self.df_processed.columns:
            self.df_processed['short_description'] = self.df_processed['short_description'].fillna('').apply(self._clean_text)
        
        # Advanced preprocessing with spaCy if available
        if use_spacy and SPACY_AVAILABLE:
            print("Applying spaCy preprocessing...")
            if 'headline' in self.df_processed.columns:
                self.df_processed['headline'] = self.df_processed['headline'].apply(self._preprocess_with_spacy)
            if 'short_description' in self.df_processed.columns:
                self.df_processed['short_description'] = self.df_processed['short_description'].apply(self._preprocess_with_spacy)
        else:
            print("Using basic preprocessing...")
            if 'headline' in self.df_processed.columns:
                self.df_processed['headline'] = self.df_processed['headline'].apply(self._basic_preprocess)
            if 'short_description' in self.df_processed.columns:
                self.df_processed['short_description'] = self.df_processed['short_description'].apply(self._basic_preprocess)
        
        # Combine text fields
        text_parts = []
        if 'headline' in self.df_processed.columns:
            text_parts.append(self.df_processed['headline'])
        if 'short_description' in self.df_processed.columns:
            text_parts.append(self.df_processed['short_description'])
        
        if text_parts:
            if len(text_parts) == 1:
                self.df_processed['combined_text'] = text_parts[0]
            else:
                self.df_processed['combined_text'] = text_parts[0] + ' ' + text_parts[1]
        else:
            self.df_processed['combined_text'] = self.df_processed.iloc[:, 0].astype(str)
        
        # Remove empty texts
        initial_count = len(self.df_processed)
        self.df_processed = self.df_processed[self.df_processed['combined_text'].str.len() > 0].reset_index(drop=True)
        final_count = len(self.df_processed)
        
        print(f"Preprocessing complete: {final_count} articles (removed {initial_count - final_count} empty)")
        print("Sample preprocessed texts:")
        for i in range(min(3, len(self.df_processed))):
            print(f"{i+1}. {self.df_processed['combined_text'].iloc[i][:100]}...")
        
        return self.df_processed
    
    def _clean_text(self, text):
        """Basic text cleaning"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r"http\S+|www\.\S+", "", text)  # Remove URLs
        text = re.sub(r"@\w+|#\w+", "", text)  # Remove mentions/hashtags
        text = re.sub(r"[^a-zA-Z\s]", "", text)  # Keep only letters and spaces
        text = re.sub(r'\s+', ' ', text).strip()  # Remove extra whitespace
        return text
    
    def _basic_preprocess(self, text):
        """Basic preprocessing without spaCy"""
        if not text or len(text.strip()) == 0:
            return ""
        
        words = text.split()
        # Remove stopwords and short words
        words = [word for word in words if word not in self.stop_words and len(word) > 2]
        return " ".join(words)
    
    def _preprocess_with_spacy(self, text):
        """Advanced preprocessing with spaCy"""
        if not text or len(text.strip()) == 0:
            return ""
        
        doc = nlp(text)
        tokens = [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop
            and not token.is_punct
            and not token.like_num
            and token.lemma_ != "-PRON-"
            and len(token.lemma_) > 2
        ]
        return " ".join(tokens)
    
    def vectorize_text(self, max_features=180000):
        """Vectorize text using TF-IDF"""
        print("="*50)
        print("TEXT VECTORIZATION")
        print("="*50)
        
        if self.df_processed is None:
            print("Please preprocess text first!")
            return None
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            stop_words='english'
        )
        
        self.X = self.vectorizer.fit_transform(self.df_processed['combined_text'])
        
        print(f"Vectorization complete!")
        print(f"Shape: {self.X.shape}")
        
        return self.X
    
    def find_optimal_clusters(self, max_clusters=10):
        """Find optimal number of clusters"""
        print("="*50)
        print("FINDING OPTIMAL CLUSTERS")
        print("="*50)
        
        if self.X is None:
            print("Please vectorize text first!")
            return None
        
        cluster_range = range(2, max_clusters + 1)
        silhouette_scores = []
        inertias = []
        
        print(f"Testing {len(cluster_range)} different cluster numbers...")
        
        for n_clusters in cluster_range:
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(self.X)
            
            silhouette_avg = silhouette_score(self.X, cluster_labels)
            silhouette_scores.append(silhouette_avg)
            inertias.append(kmeans.inertia_)
            
            print(f"  {n_clusters} clusters: Silhouette = {silhouette_avg:.3f}")
        
        # Find optimal
        optimal_idx = np.argmax(silhouette_scores)
        optimal_clusters = list(cluster_range)[optimal_idx]
        
        print(f"\nOptimal number of clusters: {optimal_clusters}")
        print(f"Best silhouette score: {silhouette_scores[optimal_idx]:.3f}")
        
        # Save plot
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            ax1.plot(cluster_range, silhouette_scores, 'bo-')
            ax1.set_xlabel('Number of Clusters')
            ax1.set_ylabel('Silhouette Score')
            ax1.set_title('Silhouette Analysis')
            ax1.grid(True)
            ax1.scatter(optimal_clusters, silhouette_scores[optimal_idx], color='red', s=100, zorder=5)
            
            ax2.plot(cluster_range, inertias, 'ro-')
            ax2.set_xlabel('Number of Clusters')
            ax2.set_ylabel('Inertia')
            ax2.set_title('Elbow Method')
            ax2.grid(True)
            
            plt.tight_layout()
            plt.savefig('optimal_clusters.png', dpi=300, bbox_inches='tight')
            print("Optimal clusters plot saved as 'optimal_clusters.png'")
            plt.close()
            
        except Exception as e:
            print(f"Error creating cluster optimization plots: {e}")
        
        return optimal_clusters
    
    def train_clustering(self, n_clusters=8):
        """Train K-means clustering"""
        print("="*50)
        print("TRAINING CLUSTERING MODEL")
        print("="*50)
        
        if self.X is None:
            print("Please vectorize text first!")
            return None
        
        # Train K-means
        print(f"Training K-means with {n_clusters} clusters...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(self.X)
        
        # Store results
        self.models['kmeans'] = kmeans
        self.cluster_results['kmeans'] = cluster_labels
        
        # Calculate metrics
        silhouette_avg = silhouette_score(self.X, cluster_labels)
        calinski_score = calinski_harabasz_score(self.X.toarray(), cluster_labels)
        
        print(f"Training complete!")
        print(f"Silhouette Score: {silhouette_avg:.3f}")
        print(f"Calinski-Harabasz Score: {calinski_score:.3f}")
        
        return kmeans, cluster_labels
    
    def analyze_clusters(self):
        """Analyze cluster content"""
        print("="*50)
        print("CLUSTER ANALYSIS")
        print("="*50)
        
        if 'kmeans' not in self.cluster_results:
            print("Please train clustering first!")
            return None
        
        cluster_labels = self.cluster_results['kmeans']
        self.df_processed['cluster'] = cluster_labels
        
        # Get feature names
        terms = self.vectorizer.get_feature_names_out()
        
        # Analyze each cluster
        unique_clusters = sorted(set(cluster_labels))
        
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_size = np.sum(cluster_mask)
            
            print(f"\n--- CLUSTER {cluster_id} ({cluster_size} articles) ---")
            
            # Get top terms
            cluster_center = self.models['kmeans'].cluster_centers_[cluster_id]
            top_indices = cluster_center.argsort()[-10:][::-1]
            top_terms = [terms[i] for i in top_indices]
            
            print("Top terms:", ", ".join(top_terms))
            
            # Show examples
            examples = self.df_processed[cluster_mask].head(3)
            print("Examples:")
            for idx, (_, article) in enumerate(examples.iterrows(), 1):
                text = article['combined_text'][:100] + "..." if len(article['combined_text']) > 100 else article['combined_text']
                category = article.get('category', 'Unknown')
                print(f"  {idx}. [{category}] {text}")
        
        return self.df_processed
    
    def visualize_clusters(self):
        """Visualize clusters using PCA"""
        print("="*50)
        print("CLUSTER VISUALIZATION")
        print("="*50)
        
        if 'kmeans' not in self.cluster_results:
            print("Please train clustering first!")
            return None
        
        cluster_labels = self.cluster_results['kmeans']
        
        # PCA for visualization
        print("Performing PCA for visualization...")
        pca = PCA(n_components=2, random_state=self.random_state)
        X_pca = pca.fit_transform(self.X.toarray())
        
        try:
            # Create visualization
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Scatter plot
            unique_labels = sorted(set(cluster_labels))
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = cluster_labels == label
                ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                           c=[colors[i]], s=50, alpha=0.7, label=f'Cluster {label}')
            
            ax1.set_xlabel('PCA Component 1')
            ax1.set_ylabel('PCA Component 2')
            ax1.set_title('K-means Clusters (PCA Visualization)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Cluster size distribution
            cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
            bars = ax2.bar(range(len(cluster_counts)), cluster_counts.values, 
                          color=colors[:len(cluster_counts)], alpha=0.7)
            ax2.set_xlabel('Cluster')
            ax2.set_ylabel('Number of Articles')
            ax2.set_title('Cluster Size Distribution')
            ax2.set_xticks(range(len(cluster_counts)))
            ax2.set_xticklabels([f'C{i}' for i in cluster_counts.index])
            
            # Add value labels on bars
            for bar, count in zip(bars, cluster_counts.values):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{count}', ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            plt.savefig('cluster_visualization.png', dpi=300, bbox_inches='tight')
            print("Cluster visualization saved as 'cluster_visualization.png'")
            plt.close()
            
        except Exception as e:
            print(f"Error creating cluster visualization: {e}")
        
        print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
        return X_pca
    
    def create_word_cloud(self):
        """Create word cloud if available"""
        if not WORDCLOUD_AVAILABLE:
            print("WordCloud not available. Skipping word cloud generation.")
            return
        
        print("="*50)
        print("CREATING WORD CLOUDS")
        print("="*50)
        
        if self.df_processed is None:
            print("Please preprocess text first!")
            return
        
        try:
            # Overall word cloud
            all_text = ' '.join(self.df_processed['combined_text'])
            
            if len(all_text.strip()) > 0:
                wordcloud = WordCloud(
                    width=800, height=400,
                    background_color='white',
                    colormap='viridis',
                    max_words=100,
                    random_state=self.random_state
                ).generate(all_text)
                
                plt.figure(figsize=(12, 6))
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.axis('off')
                plt.title('Overall Word Cloud', fontsize=16)
                plt.tight_layout()
                plt.savefig('wordcloud_overall.png', dpi=300, bbox_inches='tight')
                print("Overall word cloud saved as 'wordcloud_overall.png'")
                plt.close()
            
            # Cluster-wise word clouds (if clustering done)
            if 'cluster' in self.df_processed.columns:
                unique_clusters = sorted(self.df_processed['cluster'].unique())
                n_clusters = min(4, len(unique_clusters))  # Show max 4 clusters
                
                if n_clusters > 0:
                    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
                    axes = axes.flatten()
                    
                    for i in range(n_clusters):
                        cluster_id = unique_clusters[i]
                        cluster_mask = self.df_processed['cluster'] == cluster_id
                        cluster_text = ' '.join(self.df_processed[cluster_mask]['combined_text'])
                        
                        if len(cluster_text.strip()) > 0:
                            try:
                                cluster_wordcloud = WordCloud(
                                    width=400, height=300,
                                    background_color='white',
                                    colormap='plasma',
                                    max_words=50
                                ).generate(cluster_text)
                                
                                axes[i].imshow(cluster_wordcloud, interpolation='bilinear')
                                axes[i].set_title(f'Cluster {cluster_id} Word Cloud', fontsize=12)
                                axes[i].axis('off')
                            except ValueError:
                                axes[i].text(0.5, 0.5, f'No words for\nCluster {cluster_id}', 
                                           ha='center', va='center', transform=axes[i].transAxes)
                                axes[i].set_title(f'Cluster {cluster_id} Word Cloud', fontsize=12)
                                axes[i].axis('off')
                        else:
                            axes[i].text(0.5, 0.5, f'No text for\nCluster {cluster_id}', 
                                       ha='center', va='center', transform=axes[i].transAxes)
                            axes[i].set_title(f'Cluster {cluster_id} Word Cloud', fontsize=12)
                            axes[i].axis('off')
                    
                    # Hide unused subplots
                    for i in range(n_clusters, 4):
                        axes[i].axis('off')
                    
                    plt.tight_layout()
                    plt.savefig('wordcloud_clusters.png', dpi=300, bbox_inches='tight')
                    print("Cluster word clouds saved as 'wordcloud_clusters.png'")
                    plt.close()
                
        except Exception as e:
            print(f"Error creating word clouds: {e}")
    
    def save_model(self, filename='news_clustering_model.pkl'):
        """Save the trained model"""
        model_data = {
            'vectorizer': self.vectorizer,
            'models': self.models,
            'cluster_results': self.cluster_results,
            'df_processed': self.df_processed,
            'random_state': self.random_state
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filename}")
    
    def create_summary_report(self):
        """Create a text summary report"""
        if 'kmeans' not in self.cluster_results:
            print("No clustering results to report!")
            return
        
        report_lines = []
        report_lines.append("="*60)
        report_lines.append("NEWS CLUSTERING ANALYSIS REPORT")
        report_lines.append("="*60)
        report_lines.append(f"Dataset size: {len(self.df_processed)} articles")
        report_lines.append(f"Number of clusters: {len(set(self.cluster_results['kmeans']))}")
        report_lines.append(f"Vectorization features: {self.X.shape[1]}")
        
        # Cluster analysis
        cluster_labels = self.cluster_results['kmeans']
        terms = self.vectorizer.get_feature_names_out()
        
        for cluster_id in sorted(set(cluster_labels)):
            cluster_size = np.sum(cluster_labels == cluster_id)
            percentage = (cluster_size / len(cluster_labels)) * 100
            
            report_lines.append(f"\n--- CLUSTER {cluster_id} ---")
            report_lines.append(f"Size: {cluster_size} articles ({percentage:.1f}%)")
            
            # Top terms
            cluster_center = self.models['kmeans'].cluster_centers_[cluster_id]
            top_indices = cluster_center.argsort()[-5:][::-1]
            top_terms = [terms[i] for i in top_indices]
            report_lines.append(f"Key terms: {', '.join(top_terms)}")
            
            # Sample articles
            cluster_mask = cluster_labels == cluster_id
            examples = self.df_processed[cluster_mask].head(2)
            for idx, (_, article) in enumerate(examples.iterrows(), 1):
                text = article['combined_text'][:80] + "..." if len(article['combined_text']) > 80 else article['combined_text']
                report_lines.append(f"  Example {idx}: {text}")
        
        report_lines.append("\n" + "="*60)
        report_lines.append("ANALYSIS COMPLETE")
        report_lines.append("="*60)
        
        # Save report
        report_text = '\n'.join(report_lines)
        with open('clustering_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("Summary report saved as 'clustering_report.txt'")
        print("\nQuick Summary:")
        print(f"- {len(self.df_processed)} articles clustered into {len(set(cluster_labels))} groups")
        print(f"- Model saved and ready for inference")
        print(f"- Generated files: clustering_report.txt, *.png plots, model.pkl")


class NewsClusteringInference:
    """Simple inference class for predictions"""
    
    def __init__(self, model_path='news_clustering_model.pkl'):
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data['vectorizer']
            self.model = model_data['models']['kmeans']
            self.cluster_results = model_data['cluster_results']['kmeans']
            
            print(f"Model loaded from {model_path}")
            
        except FileNotFoundError:
            print(f"Model file {model_path} not found!")
            self.vectorizer = None
            self.model = None
        except Exception as e:
            print(f"Error loading model: {e}")
            self.vectorizer = None
            self.model = None
    
    def predict_cluster(self, text):
        """Predict cluster for new text"""
        if self.model is None or self.vectorizer is None:
            return {"error": "Model not loaded properly"}
        
        # Clean text
        cleaned_text = self._clean_text(text)
        
        # Vectorize
        X_new = self.vectorizer.transform([cleaned_text])
        
        # Predict
        cluster_pred = self.model.predict(X_new)[0]
        
        # Get cluster info
        cluster_size = np.sum(self.cluster_results == cluster_pred)
        
        return {
            'predicted_cluster': int(cluster_pred),
            'cluster_size': int(cluster_size),
            'cleaned_text': cleaned_text,
            'original_text': text
        }
    
    def _clean_text(self, text):
        """Basic text cleaning for inference"""
        text = str(text).lower()
        text = re.sub(r"http\S+|www\.\S+", "", text)
        text = re.sub(r"@\w+|#\w+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text


def run_complete_demo():
    """Run complete news clustering demo"""
    print("🚀 News Clustering Pipeline Demo (Fixed Version)")
    print("=" * 60)
    
    try:
        # Initialize pipeline
        pipeline = NewsClusteringPipeline(sample_size=180000)
        
        # Step 1: Load data
        print("\n📊 Step 1: Loading data...")
        df = pipeline.load_data()
        if df is None:
            print("Failed to load data!")
            return None
        
        # Step 2: Basic EDA
        print("\n📈 Step 2: Basic EDA...")
        pipeline.basic_eda()
        
        # Step 3: Preprocessing
        print("\n🔧 Step 3: Text Preprocessing...")
        processed_df = pipeline.preprocess_text()
        if processed_df is None:
            print("Failed to preprocess text!")
            return None
        
        # Step 4: Vectorization
        print("\n🔢 Step 4: Text Vectorization...")
        X = pipeline.vectorize_text(max_features=2000)
        if X is None:
            print("Failed to vectorize text!")
            return None
        
        # Step 5: Find optimal clusters
        print("\n🎯 Step 5: Finding Optimal Clusters...")
        optimal_clusters = pipeline.find_optimal_clusters(max_clusters=8)
        if optimal_clusters is None:
            optimal_clusters = 5  # Default fallback
        
        # Step 6: Train model
        print("\n🤖 Step 6: Training Clustering Model...")
        model_result = pipeline.train_clustering(n_clusters=optimal_clusters)
        if model_result is None:
            print("Failed to train clustering model!")
            return None
        
        # Step 7: Analyze results
        print("\n🔍 Step 7: Analyzing Clusters...")
        analysis_result = pipeline.analyze_clusters()
        if analysis_result is None:
            print("Failed to analyze clusters!")
            return None
        
        # Step 8: Visualize
        print("\n📊 Step 8: Creating Visualizations...")
        pipeline.visualize_clusters()
        
        # Step 9: Word clouds (if available)
        print("\n☁️  Step 9: Creating Word Clouds...")
        pipeline.create_word_cloud()
        
        # Step 10: Save everything
        print("\n💾 Step 10: Saving Results...")
        pipeline.save_model('news_clustering_model.pkl')
        pipeline.create_summary_report()
        
        print("\n✅ Demo completed successfully!")
        print("\nGenerated files:")
        print("- news_clustering_model.pkl (trained model)")
        print("- clustering_report.txt (detailed analysis)")
        print("- eda_plots.png (exploratory data analysis)")
        print("- optimal_clusters.png (cluster optimization)")
        print("- cluster_visualization.png (cluster plots)")
        if WORDCLOUD_AVAILABLE:
            print("- wordcloud_*.png (word cloud visualizations)")
        
        return pipeline
    
    except Exception as e:
        print(f"Error in demo: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_inference():
    """Test inference functionality"""
    print("\n🔮 Testing Inference...")
    print("=" * 30)
    
    try:
        # Load model for inference
        inference = NewsClusteringInference('news_clustering_model.pkl')
        
        if inference.model is None:
            print("No trained model found. Please run the complete demo first.")
            return
        
        # Test samples
        test_articles = [
            "Apple announces new iPhone with advanced AI capabilities and machine learning features",
            "Federal Reserve raises interest rates to combat inflation in the economy",
            "Tech startup develops revolutionary quantum computing breakthrough",
            "Stock market volatility continues amid economic uncertainty"
        ]
        
        print("\nTesting predictions on sample articles:")
        print("-" * 50)
        
        for i, article in enumerate(test_articles, 1):
            print(f"\nTest {i}:")
            print(f"Article: {article}")
            
            result = inference.predict_cluster(article)
            
            if "error" not in result:
                print(f"Predicted Cluster: {result['predicted_cluster']}")
                print(f"Cluster Size: {result['cluster_size']} articles")
                print(f"Cleaned Text: {result['cleaned_text'][:60]}...")
            else:
                print(f"Error: {result['error']}")
        
        print("\n✅ Inference testing complete!")
        
    except Exception as e:
        print(f"Error in inference testing: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main function to run the complete pipeline"""
    print("News Clustering Pipeline - Main Entry Point")
    print("=" * 50)
    
    # Run complete demo
    pipeline = run_complete_demo()
    
    if pipeline is not None:
        # Test inference
        test_inference()
        
        print("\n🎉 All tasks completed successfully!")
        print("\nTo use the trained model later:")
        print("```python")
        print("from your_script import NewsClusteringInference")
        print("inference = NewsClusteringInference('news_clustering_model.pkl')")
        print("result = inference.predict_cluster('Your news article text here')")
        print("print(result)")
        print("```")
    else:
        print("\n❌ Pipeline failed. Check error messages above.")


if __name__ == "__main__":
    main()