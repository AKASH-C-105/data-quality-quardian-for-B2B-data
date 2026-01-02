"""
LLM Processor for data standardization, normalization, and job mapping.
Uses Google Gemini for intelligent data processing.
"""
import os
import json
import pandas as pd
from typing import Dict, List, Tuple, Optional
from config import Config

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class LLMProcessor:
    """
    LLM-based processor for data standardization and job mapping.
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize the LLM processor.
        
        Args:
            api_key: Google API key (optional, will use env var if not provided)
        """
        self.api_key = api_key or Config.GOOGLE_API_KEY
        self.model = None
        self.is_configured = False
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.is_configured = True
            except Exception as e:
                print(f"Failed to configure Gemini: {e}")
        
        # Job function categories for mapping
        self.job_functions = Config.JOB_FUNCTIONS
        
        # Fallback mappings when LLM is not available
        self.job_title_keywords = {
            'Sales': ['sales', 'account executive', 'bdr', 'sdr', 'business development', 'account manager', 'sales manager', 'revenue'],
            'Marketing': ['marketing', 'content', 'seo', 'social media', 'brand', 'communications', 'pr', 'public relations', 'growth'],
            'IT/Engineering': ['engineer', 'developer', 'software', 'devops', 'data scientist', 'architect', 'programmer', 'technical', 'it ', 'technology', 'sre', 'qa', 'quality'],
            'Human Resources': ['hr', 'human resources', 'recruiter', 'recruiting', 'talent', 'people operations', 'culture'],
            'Finance': ['finance', 'accounting', 'accountant', 'cfo', 'controller', 'treasury', 'financial', 'budget'],
            'Operations': ['operations', 'ops', 'supply chain', 'logistics', 'procurement', 'facilities'],
            'Legal': ['legal', 'lawyer', 'attorney', 'counsel', 'compliance', 'regulatory'],
            'Customer Success': ['customer success', 'customer service', 'support', 'client success', 'customer experience'],
            'Product': ['product manager', 'product owner', 'product design', 'ux', 'ui', 'user experience'],
            'Executive': ['ceo', 'cto', 'coo', 'cmo', 'cfo', 'chief', 'president', 'vp', 'vice president', 'director', 'head of', 'founder', 'co-founder']
        }
        
        # Industry standardization mappings
        self.industry_mappings = {
            'tech': 'Information Technology',
            'technology': 'Information Technology',
            'it': 'Information Technology',
            'software': 'Software & Technology',
            'saas': 'Software as a Service',
            'fintech': 'Financial Technology',
            'healthtech': 'Healthcare Technology',
            'edtech': 'Education Technology',
            'healthcare': 'Healthcare',
            'health': 'Healthcare',
            'medical': 'Healthcare',
            'pharma': 'Pharmaceuticals',
            'pharmaceutical': 'Pharmaceuticals',
            'finance': 'Financial Services',
            'financial': 'Financial Services',
            'banking': 'Banking',
            'insurance': 'Insurance',
            'retail': 'Retail',
            'ecommerce': 'E-Commerce',
            'e-commerce': 'E-Commerce',
            'manufacturing': 'Manufacturing',
            'automotive': 'Automotive',
            'auto': 'Automotive',
            'telecom': 'Telecommunications',
            'telecommunications': 'Telecommunications',
            'media': 'Media & Entertainment',
            'entertainment': 'Media & Entertainment',
            'education': 'Education',
            'consulting': 'Consulting',
            'legal': 'Legal Services',
            'real estate': 'Real Estate',
            'realestate': 'Real Estate',
            'construction': 'Construction',
            'energy': 'Energy',
            'oil': 'Oil & Gas',
            'gas': 'Oil & Gas',
            'transportation': 'Transportation & Logistics',
            'logistics': 'Transportation & Logistics',
            'food': 'Food & Beverage',
            'beverage': 'Food & Beverage',
            'hospitality': 'Hospitality',
            'travel': 'Travel & Tourism',
            'tourism': 'Travel & Tourism',
            'nonprofit': 'Non-Profit',
            'non-profit': 'Non-Profit',
            'government': 'Government',
            'public sector': 'Government',
        }
    
    def map_job_title(self, title: str) -> Tuple[str, float]:
        """
        Map a job title to a normalized function category.
        
        Args:
            title: Job title to map
            
        Returns:
            Tuple of (normalized_function, confidence_score)
        """
        if pd.isna(title) or str(title).strip() == '':
            return 'Other', 0.0
        
        title_lower = str(title).strip().lower()
        
        # Try LLM first if configured
        if self.is_configured and self.model:
            try:
                result = self._llm_map_job_title(title)
                if result:
                    return result
            except Exception as e:
                print(f"LLM job mapping failed: {e}")
        
        # Fallback to rule-based mapping
        for function, keywords in self.job_title_keywords.items():
            for keyword in keywords:
                if keyword in title_lower:
                    # Calculate confidence based on keyword match
                    confidence = 0.85 if len(keyword) > 3 else 0.7
                    return function, confidence
        
        return 'Other', 0.5
    
    def _llm_map_job_title(self, title: str) -> Optional[Tuple[str, float]]:
        """
        Use LLM to map job title to function.
        """
        prompt = f"""Map the following job title to one of these function categories:
{', '.join(self.job_functions)}

Job Title: {title}

Respond in JSON format only:
{{"function": "category_name", "confidence": 0.0-1.0}}"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            # Extract JSON from response
            if '{' in text and '}' in text:
                json_str = text[text.find('{'):text.rfind('}')+1]
                result = json.loads(json_str)
                function = result.get('function', 'Other')
                confidence = float(result.get('confidence', 0.5))
                
                # Validate function is in our list
                if function not in self.job_functions:
                    function = 'Other'
                
                return function, min(confidence, 1.0)
        except Exception as e:
            print(f"LLM parsing error: {e}")
        
        return None
    
    def standardize_industry(self, industry: str) -> Tuple[str, float]:
        """
        Standardize industry name.
        
        Args:
            industry: Industry name to standardize
            
        Returns:
            Tuple of (standardized_industry, confidence_score)
        """
        if pd.isna(industry) or str(industry).strip() == '':
            return industry, 0.0
        
        industry_lower = str(industry).strip().lower()
        
        # Try LLM first if configured
        if self.is_configured and self.model:
            try:
                result = self._llm_standardize_industry(industry)
                if result:
                    return result
            except Exception as e:
                print(f"LLM industry standardization failed: {e}")
        
        # Fallback to rule-based mapping
        for key, standard in self.industry_mappings.items():
            if key in industry_lower:
                return standard, 0.9
        
        # Return original with lower confidence if no mapping found
        return industry, 0.5
    
    def _llm_standardize_industry(self, industry: str) -> Optional[Tuple[str, float]]:
        """
        Use LLM to standardize industry name.
        """
        prompt = f"""Standardize the following industry name to a professional, commonly-used industry category.

Input Industry: {industry}

Respond in JSON format only:
{{"industry": "standardized_name", "confidence": 0.0-1.0}}"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            if '{' in text and '}' in text:
                json_str = text[text.find('{'):text.rfind('}')+1]
                result = json.loads(json_str)
                standardized = result.get('industry', industry)
                confidence = float(result.get('confidence', 0.5))
                
                return standardized, min(confidence, 1.0)
        except Exception as e:
            print(f"LLM parsing error: {e}")
        
        return None
    
    def standardize_company_name(self, name: str) -> Tuple[str, float]:
        """
        Standardize company name.
        
        Args:
            name: Company name to standardize
            
        Returns:
            Tuple of (standardized_name, confidence_score)
        """
        if pd.isna(name) or str(name).strip() == '':
            return name, 0.0
        
        # Try LLM if configured
        if self.is_configured and self.model:
            try:
                result = self._llm_standardize_company(name)
                if result:
                    return result
            except Exception as e:
                print(f"LLM company standardization failed: {e}")
        
        # Basic cleanup as fallback
        cleaned = str(name).strip()
        # Remove extra whitespace
        cleaned = ' '.join(cleaned.split())
        
        return cleaned, 0.7
    
    def _llm_standardize_company(self, name: str) -> Optional[Tuple[str, float]]:
        """
        Use LLM to standardize company name.
        """
        prompt = f"""Standardize the following company name to its official/common name.
For example: "MS" -> "Microsoft", "FB" -> "Meta"

Input Company: {name}

If the company name is already standard or you don't recognize it, return it as-is with lower confidence.

Respond in JSON format only:
{{"company": "standardized_name", "confidence": 0.0-1.0}}"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            if '{' in text and '}' in text:
                json_str = text[text.find('{'):text.rfind('}')+1]
                result = json.loads(json_str)
                standardized = result.get('company', name)
                confidence = float(result.get('confidence', 0.5))
                
                return standardized, min(confidence, 1.0)
        except Exception as e:
            print(f"LLM parsing error: {e}")
        
        return None
    
    def suggest_domain_correction(self, domain: str, company_name: str = None) -> Tuple[str, float]:
        """
        Suggest domain correction based on company name.
        
        Args:
            domain: Current domain
            company_name: Company name for context
            
        Returns:
            Tuple of (suggested_domain, confidence_score)
        """
        if pd.isna(domain) or str(domain).strip() == '':
            return domain, 0.0
        
        if self.is_configured and self.model and company_name:
            try:
                result = self._llm_suggest_domain(domain, company_name)
                if result:
                    return result
            except Exception as e:
                print(f"LLM domain suggestion failed: {e}")
        
        return domain, 0.5
    
    def _llm_suggest_domain(self, domain: str, company_name: str) -> Optional[Tuple[str, float]]:
        """
        Use LLM to suggest domain correction.
        """
        prompt = f"""Check if the domain matches the company name and suggest a correction if needed.

Company: {company_name}
Current Domain: {domain}

If the domain looks correct, return it as-is. If it looks incorrect or could be a typo, suggest the correct domain.

Respond in JSON format only:
{{"domain": "correct_domain", "confidence": 0.0-1.0, "is_correction": true/false}}"""
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()
            
            if '{' in text and '}' in text:
                json_str = text[text.find('{'):text.rfind('}')+1]
                result = json.loads(json_str)
                suggested = result.get('domain', domain)
                confidence = float(result.get('confidence', 0.5))
                
                return suggested, min(confidence, 1.0)
        except Exception as e:
            print(f"LLM parsing error: {e}")
        
        return None
    
    def process_dataframe(self, df: pd.DataFrame, data_type: str = 'company') -> Tuple[pd.DataFrame, Dict]:
        """
        Process entire dataframe with LLM-based standardization.
        
        Args:
            df: Input dataframe
            data_type: Type of data ('company' or 'people')
            
        Returns:
            Tuple of (processed_dataframe, llm_corrections)
        """
        df = df.copy()
        df.columns = df.columns.str.lower().str.strip()
        
        corrections = {
            'job_mappings': [],
            'industry_standardizations': [],
            'company_standardizations': [],
            'domain_corrections': []
        }
        
        # Process job titles (for people data)
        if 'title' in df.columns:
            job_functions = []
            job_confidences = []
            
            for idx, title in df['title'].items():
                function, confidence = self.map_job_title(title)
                job_functions.append(function)
                job_confidences.append(confidence)
                
                if function != 'Other' and confidence > 0.6:
                    corrections['job_mappings'].append({
                        'original': str(title),
                        'mapped_to': function,
                        'confidence': confidence
                    })
            
            df['_job_function'] = job_functions
            df['_job_function_confidence'] = job_confidences
        
        # Process role_function if exists
        if 'role_function' in df.columns and 'title' in df.columns:
            # If role_function is empty but title exists, use mapped function
            for idx in df.index:
                if pd.isna(df.at[idx, 'role_function']) or str(df.at[idx, 'role_function']).strip() == '':
                    if '_job_function' in df.columns:
                        df.at[idx, 'role_function'] = df.at[idx, '_job_function']
        
        # Process industries (for company data)
        if 'industry' in df.columns:
            standardized_industries = []
            industry_confidences = []
            
            for idx, industry in df['industry'].items():
                std_industry, confidence = self.standardize_industry(industry)
                standardized_industries.append(std_industry)
                industry_confidences.append(confidence)
                
                if str(industry).lower() != str(std_industry).lower() and confidence > 0.6:
                    corrections['industry_standardizations'].append({
                        'original': str(industry),
                        'standardized': std_industry,
                        'confidence': confidence
                    })
            
            df['_industry_standardized'] = standardized_industries
            df['_industry_confidence'] = industry_confidences
        
        # Process company names
        if 'name' in df.columns and data_type == 'company':
            standardized_names = []
            name_confidences = []
            
            for idx, name in df['name'].items():
                std_name, confidence = self.standardize_company_name(name)
                standardized_names.append(std_name)
                name_confidences.append(confidence)
                
                if str(name) != std_name and confidence > 0.7:
                    corrections['company_standardizations'].append({
                        'original': str(name),
                        'standardized': std_name,
                        'confidence': confidence
                    })
            
            df['_name_standardized'] = standardized_names
            df['_name_confidence'] = name_confidences
        
        return df, corrections
    
    def get_status(self) -> Dict:
        """
        Get the status of the LLM processor.
        
        Returns:
            Dictionary with status information
        """
        return {
            'gemini_available': GEMINI_AVAILABLE,
            'is_configured': self.is_configured,
            'api_key_set': bool(self.api_key),
            'model': 'gemini-1.5-flash' if self.is_configured else None
        }
