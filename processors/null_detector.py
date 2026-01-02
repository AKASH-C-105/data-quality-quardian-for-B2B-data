"""
Rule-based null record detection.
Detects and separates records with missing/null values in critical fields.
"""
import pandas as pd
from typing import Tuple, Dict, List
from config import Config


class NullDetector:
    """
    Rule-based null record detector.
    Identifies records with missing values in required fields.
    """
    
    def __init__(self, data_type: str = 'company'):
        """
        Initialize the null detector.
        
        Args:
            data_type: Type of data ('company' or 'people')
        """
        self.data_type = data_type
        self.required_fields = (
            Config.COMPANY_REQUIRED_FIELDS 
            if data_type == 'company' 
            else Config.PEOPLE_REQUIRED_FIELDS
        )
    
    def detect(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        Detect null records in the dataframe.
        
        Args:
            df: Input dataframe
            
        Returns:
            Tuple of (clean_records, null_records, stats)
        """
        # Normalize column names to lowercase
        df.columns = df.columns.str.lower().str.strip()
        
        # Find which required fields exist in the dataframe
        existing_required = [f for f in self.required_fields if f in df.columns]
        
        if not existing_required:
            # If no required fields found, check all columns for nulls
            existing_required = list(df.columns)
        
        # Create mask for null values
        null_mask = pd.Series([False] * len(df), index=df.index)
        null_details = {}
        
        for field in existing_required:
            if field in df.columns:
                # Check for null, empty string, or whitespace only
                field_nulls = (
                    df[field].isna() | 
                    (df[field].astype(str).str.strip() == '') |
                    (df[field].astype(str).str.lower() == 'nan') |
                    (df[field].astype(str).str.lower() == 'null') |
                    (df[field].astype(str).str.lower() == 'none')
                )
                null_mask = null_mask | field_nulls
                null_details[field] = field_nulls.sum()
        
        # Separate clean and null records
        clean_records = df[~null_mask].copy()
        null_records = df[null_mask].copy()
        
        # Add null field indicators to null records
        if len(null_records) > 0:
            null_fields = []
            for idx in null_records.index:
                fields_with_nulls = []
                for field in existing_required:
                    if field in df.columns:
                        val = df.at[idx, field]
                        if pd.isna(val) or str(val).strip() == '' or str(val).lower() in ['nan', 'null', 'none']:
                            fields_with_nulls.append(field)
                null_fields.append(', '.join(fields_with_nulls))
            null_records['_null_fields'] = null_fields
        
        # Compile statistics
        stats = {
            'total_records': len(df),
            'clean_records': len(clean_records),
            'null_records': len(null_records),
            'null_percentage': round((len(null_records) / len(df)) * 100, 2) if len(df) > 0 else 0,
            'null_by_field': null_details,
            'required_fields_checked': existing_required
        }
        
        return clean_records, null_records, stats
    
    def get_null_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get a summary of null values across all fields.
        
        Args:
            df: Input dataframe
            
        Returns:
            Dictionary with null counts per field
        """
        summary = {}
        for col in df.columns:
            null_count = (
                df[col].isna() | 
                (df[col].astype(str).str.strip() == '') |
                (df[col].astype(str).str.lower().isin(['nan', 'null', 'none']))
            ).sum()
            if null_count > 0:
                summary[col] = int(null_count)
        return summary
