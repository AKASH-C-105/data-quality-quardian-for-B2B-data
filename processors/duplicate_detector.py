"""
Rule-based duplicate record detection.
Uses exact matching and fuzzy string matching to identify duplicates.
"""
import pandas as pd
from typing import Tuple, Dict, List
from fuzzywuzzy import fuzz
from config import Config


class DuplicateDetector:
    """
    Rule-based duplicate detector using exact and fuzzy matching.
    """
    
    def __init__(self, data_type: str = 'company', similarity_threshold: int = None):
        """
        Initialize the duplicate detector.
        
        Args:
            data_type: Type of data ('company' or 'people')
            similarity_threshold: Minimum similarity score (0-100) to consider as duplicate
        """
        self.data_type = data_type
        self.similarity_threshold = similarity_threshold or Config.DUPLICATE_SIMILARITY_THRESHOLD
        
        # Define key fields for exact matching based on data type
        if data_type == 'company':
            self.exact_match_fields = ['domain', 'website']
            self.fuzzy_match_fields = ['name']
        else:
            self.exact_match_fields = ['email']
            self.fuzzy_match_fields = ['name']
    
    def detect(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        Detect duplicate records in the dataframe.
        
        Args:
            df: Input dataframe
            
        Returns:
            Tuple of (unique_records, duplicate_records, stats)
        """
        if len(df) == 0:
            return df, pd.DataFrame(), {'total_records': 0, 'unique_records': 0, 'duplicate_records': 0}
        
        # Normalize column names
        df = df.copy()
        df.columns = df.columns.str.lower().str.strip()
        
        # Add original index for tracking
        df['_original_index'] = df.index
        
        # Track duplicate groups
        duplicate_groups = []
        processed_indices = set()
        
        # First pass: Exact matching on key fields
        for field in self.exact_match_fields:
            if field in df.columns:
                # Find exact duplicates
                duplicates = df[df.duplicated(subset=[field], keep=False)]
                if len(duplicates) > 0:
                    for value in duplicates[field].unique():
                        if pd.notna(value) and str(value).strip() != '':
                            group_indices = df[df[field] == value].index.tolist()
                            if len(group_indices) > 1:
                                duplicate_groups.append({
                                    'indices': group_indices,
                                    'match_type': 'exact',
                                    'match_field': field,
                                    'match_value': str(value),
                                    'similarity': 100
                                })
                                processed_indices.update(group_indices)
        
        # Second pass: Fuzzy matching on name fields
        for field in self.fuzzy_match_fields:
            if field in df.columns:
                values = df[field].dropna().astype(str).str.strip().str.lower()
                indices = values.index.tolist()
                
                for i, idx1 in enumerate(indices):
                    if idx1 in processed_indices:
                        continue
                    
                    val1 = values.loc[idx1]
                    if not val1:
                        continue
                    
                    for idx2 in indices[i+1:]:
                        if idx2 in processed_indices:
                            continue
                        
                        val2 = values.loc[idx2]
                        if not val2:
                            continue
                        
                        # Calculate similarity using token sort ratio
                        similarity = fuzz.token_sort_ratio(val1, val2)
                        
                        if similarity >= self.similarity_threshold:
                            # Check if idx1 is already in a group
                            found_group = False
                            for group in duplicate_groups:
                                if idx1 in group['indices']:
                                    if idx2 not in group['indices']:
                                        group['indices'].append(idx2)
                                        processed_indices.add(idx2)
                                    found_group = True
                                    break
                            
                            if not found_group:
                                duplicate_groups.append({
                                    'indices': [idx1, idx2],
                                    'match_type': 'fuzzy',
                                    'match_field': field,
                                    'match_value': f"{val1} ≈ {val2}",
                                    'similarity': similarity
                                })
                                processed_indices.update([idx1, idx2])
        
        # Create duplicate records dataframe
        all_duplicate_indices = set()
        duplicate_info = {}
        
        for group in duplicate_groups:
            for idx in group['indices']:
                all_duplicate_indices.add(idx)
                if idx not in duplicate_info:
                    duplicate_info[idx] = {
                        'match_type': group['match_type'],
                        'match_field': group['match_field'],
                        'match_value': group['match_value'],
                        'similarity': group['similarity'],
                        'group_size': len(group['indices'])
                    }
        
        # Separate unique and duplicate records
        unique_mask = ~df.index.isin(all_duplicate_indices)
        unique_records = df[unique_mask].drop(columns=['_original_index']).copy()
        
        # For duplicates, keep first occurrence as unique, rest as duplicates
        duplicate_records = pd.DataFrame()
        kept_first = set()
        
        for group in duplicate_groups:
            first_idx = group['indices'][0]
            kept_first.add(first_idx)
            
            for idx in group['indices'][1:]:
                row = df.loc[idx].copy()
                row['_duplicate_of'] = first_idx
                row['_match_type'] = group['match_type']
                row['_match_field'] = group['match_field']
                row['_similarity'] = group['similarity']
                duplicate_records = pd.concat([duplicate_records, row.to_frame().T])
        
        # Add first occurrences back to unique records
        for idx in kept_first:
            if idx not in unique_records.index:
                row = df.loc[idx].drop('_original_index')
                unique_records = pd.concat([unique_records, row.to_frame().T])
        
        if len(duplicate_records) > 0:
            duplicate_records = duplicate_records.drop(columns=['_original_index'], errors='ignore')
        
        # Compile statistics
        stats = {
            'total_records': len(df),
            'unique_records': len(unique_records),
            'duplicate_records': len(duplicate_records),
            'duplicate_groups': len(duplicate_groups),
            'duplicate_percentage': round((len(duplicate_records) / len(df)) * 100, 2) if len(df) > 0 else 0,
            'exact_matches': sum(1 for g in duplicate_groups if g['match_type'] == 'exact'),
            'fuzzy_matches': sum(1 for g in duplicate_groups if g['match_type'] == 'fuzzy'),
            'similarity_threshold': self.similarity_threshold
        }
        
        return unique_records, duplicate_records, stats
    
    def find_similar(self, df: pd.DataFrame, field: str, value: str, top_n: int = 5) -> List[Dict]:
        """
        Find similar values in a specific field.
        
        Args:
            df: Input dataframe
            field: Field to search in
            value: Value to compare against
            top_n: Number of top matches to return
            
        Returns:
            List of matches with similarity scores
        """
        if field not in df.columns:
            return []
        
        matches = []
        value_lower = str(value).strip().lower()
        
        for idx, row_value in df[field].items():
            if pd.isna(row_value):
                continue
            
            row_value_lower = str(row_value).strip().lower()
            similarity = fuzz.token_sort_ratio(value_lower, row_value_lower)
            
            if similarity > 0:
                matches.append({
                    'index': idx,
                    'value': row_value,
                    'similarity': similarity
                })
        
        # Sort by similarity and return top N
        matches.sort(key=lambda x: x['similarity'], reverse=True)
        return matches[:top_n]
