"""
Data validation module.
Validates email, phone, domain, and other field formats.
"""
import re
import pandas as pd
from typing import Dict, List, Tuple
from email_validator import validate_email, EmailNotValidError
import phonenumbers


class DataValidator:
    """
    Rule-based data validator for common field formats.
    """
    
    def __init__(self):
        """Initialize the validator with regex patterns."""
        # Domain pattern (basic)
        self.domain_pattern = re.compile(
            r'^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$'
        )
        
        # URL pattern
        self.url_pattern = re.compile(
            r'^https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)$'
        )
        
        # Country name standardization mapping
        self.country_mapping = {
            'usa': 'United States',
            'us': 'United States',
            'u.s.': 'United States',
            'u.s.a.': 'United States',
            'america': 'United States',
            'uk': 'United Kingdom',
            'u.k.': 'United Kingdom',
            'great britain': 'United Kingdom',
            'england': 'United Kingdom',
            'uae': 'United Arab Emirates',
            'u.a.e.': 'United Arab Emirates',
        }
    
    def validate_email_field(self, email: str) -> Tuple[bool, str]:
        """
        Validate an email address.
        
        Args:
            email: Email address to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if pd.isna(email) or str(email).strip() == '':
            return False, 'Empty email'
        
        try:
            # Validate and normalize email
            valid = validate_email(str(email).strip(), check_deliverability=False)
            return True, ''
        except EmailNotValidError as e:
            return False, str(e)
    
    def validate_phone(self, phone: str, country_code: str = 'US') -> Tuple[bool, str, str]:
        """
        Validate a phone number.
        
        Args:
            phone: Phone number to validate
            country_code: Default country code
            
        Returns:
            Tuple of (is_valid, error_message, formatted_number)
        """
        if pd.isna(phone) or str(phone).strip() == '':
            return False, 'Empty phone number', ''
        
        try:
            # Parse phone number
            parsed = phonenumbers.parse(str(phone).strip(), country_code)
            
            if not phonenumbers.is_valid_number(parsed):
                return False, 'Invalid phone number format', ''
            
            # Format in international format
            formatted = phonenumbers.format_number(
                parsed, 
                phonenumbers.PhoneNumberFormat.INTERNATIONAL
            )
            return True, '', formatted
        except Exception as e:
            return False, str(e), ''
    
    def validate_domain(self, domain: str) -> Tuple[bool, str]:
        """
        Validate a domain name.
        
        Args:
            domain: Domain name to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if pd.isna(domain) or str(domain).strip() == '':
            return False, 'Empty domain'
        
        domain = str(domain).strip().lower()
        
        # Remove common prefixes
        domain = re.sub(r'^https?://', '', domain)
        domain = re.sub(r'^www\.', '', domain)
        domain = domain.split('/')[0]  # Remove path
        
        if self.domain_pattern.match(domain):
            return True, ''
        else:
            return False, 'Invalid domain format'
    
    def validate_url(self, url: str) -> Tuple[bool, str]:
        """
        Validate a URL.
        
        Args:
            url: URL to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if pd.isna(url) or str(url).strip() == '':
            return False, 'Empty URL'
        
        url = str(url).strip()
        
        # Add https:// if no protocol
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        
        if self.url_pattern.match(url):
            return True, ''
        else:
            return False, 'Invalid URL format'
    
    def standardize_country(self, country: str) -> str:
        """
        Standardize country name.
        
        Args:
            country: Country name to standardize
            
        Returns:
            Standardized country name
        """
        if pd.isna(country) or str(country).strip() == '':
            return country
        
        country_lower = str(country).strip().lower()
        return self.country_mapping.get(country_lower, country)
    
    def validate_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Validate all fields in a dataframe.
        
        Args:
            df: Input dataframe
            
        Returns:
            Tuple of (dataframe with validation columns, validation stats)
        """
        df = df.copy()
        df.columns = df.columns.str.lower().str.strip()
        
        validation_issues = []
        stats = {
            'total_records': len(df),
            'records_with_issues': 0,
            'issues_by_type': {}
        }
        
        # Validate emails
        if 'email' in df.columns:
            email_valid = []
            email_errors = []
            for email in df['email']:
                is_valid, error = self.validate_email_field(email)
                email_valid.append(is_valid)
                email_errors.append(error if not is_valid else '')
            
            df['_email_valid'] = email_valid
            df['_email_error'] = email_errors
            invalid_count = sum(1 for v in email_valid if not v)
            if invalid_count > 0:
                stats['issues_by_type']['invalid_email'] = invalid_count
        
        # Validate phones
        if 'phone' in df.columns:
            phone_valid = []
            phone_formatted = []
            phone_errors = []
            for phone in df['phone']:
                is_valid, error, formatted = self.validate_phone(phone)
                phone_valid.append(is_valid)
                phone_formatted.append(formatted)
                phone_errors.append(error if not is_valid else '')
            
            df['_phone_valid'] = phone_valid
            df['_phone_formatted'] = phone_formatted
            df['_phone_error'] = phone_errors
            invalid_count = sum(1 for v in phone_valid if not v)
            if invalid_count > 0:
                stats['issues_by_type']['invalid_phone'] = invalid_count
        
        # Validate domains
        if 'domain' in df.columns:
            domain_valid = []
            domain_errors = []
            for domain in df['domain']:
                is_valid, error = self.validate_domain(domain)
                domain_valid.append(is_valid)
                domain_errors.append(error if not is_valid else '')
            
            df['_domain_valid'] = domain_valid
            df['_domain_error'] = domain_errors
            invalid_count = sum(1 for v in domain_valid if not v)
            if invalid_count > 0:
                stats['issues_by_type']['invalid_domain'] = invalid_count
        
        # Validate websites/URLs
        if 'website' in df.columns:
            url_valid = []
            url_errors = []
            for url in df['website']:
                is_valid, error = self.validate_url(url)
                url_valid.append(is_valid)
                url_errors.append(error if not is_valid else '')
            
            df['_website_valid'] = url_valid
            df['_website_error'] = url_errors
            invalid_count = sum(1 for v in url_valid if not v)
            if invalid_count > 0:
                stats['issues_by_type']['invalid_website'] = invalid_count
        
        # Standardize countries
        if 'country' in df.columns:
            df['_country_standardized'] = df['country'].apply(self.standardize_country)
            changed = (df['country'].astype(str).str.lower() != df['_country_standardized'].astype(str).str.lower()).sum()
            if changed > 0:
                stats['issues_by_type']['country_standardized'] = int(changed)
        
        # Count records with any issues
        issue_columns = [col for col in df.columns if col.endswith('_valid')]
        if issue_columns:
            has_issue = df[issue_columns].apply(lambda x: not all(x), axis=1)
            stats['records_with_issues'] = int(has_issue.sum())
        
        return df, stats
