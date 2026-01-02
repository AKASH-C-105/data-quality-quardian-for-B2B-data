"""
AI-Powered Data Quality Guardian for B2B Datasets
Main Flask application.
"""
import os
import uuid
import json
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np

from config import Config
from processors import NullDetector, DuplicateDetector, DataValidator, LLMProcessor

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'data-quality-guardian-secret-key-2024'
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH

# Initialize application directories
Config.init_app()

# Store processing jobs (in-memory for simplicity)
processing_jobs = {}


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif pd.isna(obj):
        return None
    else:
        return obj


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def detect_data_type(df):
    """
    Detect if the data is company or people data based on columns.
    """
    df.columns = df.columns.str.lower().str.strip()
    
    company_indicators = ['domain', 'website', 'industry', 'size', 'revenue']
    people_indicators = ['email', 'title', 'phone', 'role_function']
    
    company_score = sum(1 for col in company_indicators if col in df.columns)
    people_score = sum(1 for col in people_indicators if col in df.columns)
    
    return 'people' if people_score > company_score else 'company'


def calculate_quality_score(null_stats, dup_stats, validation_stats):
    """
    Calculate overall data quality score (0-100).
    """
    total_records = null_stats.get('total_records', 0)
    if total_records == 0:
        return 0
    
    # Deduct points for issues
    null_penalty = (null_stats.get('null_records', 0) / total_records) * 30
    dup_penalty = (dup_stats.get('duplicate_records', 0) / total_records) * 30
    validation_penalty = (validation_stats.get('records_with_issues', 0) / total_records) * 40
    
    score = 100 - null_penalty - dup_penalty - validation_penalty
    return max(0, round(score, 1))


def process_csv(filepath, job_id):
    """
    Process uploaded CSV file through all quality checks.
    """
    try:
        # Update job status
        processing_jobs[job_id]['status'] = 'processing'
        processing_jobs[job_id]['progress'] = 10
        
        # Read CSV
        df = pd.read_csv(filepath)
        original_count = len(df)
        
        # Detect data type
        data_type = detect_data_type(df)
        processing_jobs[job_id]['data_type'] = data_type
        processing_jobs[job_id]['progress'] = 20
        
        # Step 1: Null Detection (Rule-based)
        null_detector = NullDetector(data_type)
        clean_df, null_df, null_stats = null_detector.detect(df)
        processing_jobs[job_id]['progress'] = 35
        
        # Step 2: Duplicate Detection (Rule-based)
        dup_detector = DuplicateDetector(data_type)
        unique_df, dup_df, dup_stats = dup_detector.detect(clean_df)
        processing_jobs[job_id]['progress'] = 50
        
        # Step 3: Data Validation
        validator = DataValidator()
        validated_df, validation_stats = validator.validate_dataframe(unique_df)
        processing_jobs[job_id]['progress'] = 65
        
        # Step 4: LLM Processing (Standardization, Normalization, Job Mapping)
        llm_processor = LLMProcessor()
        processed_df, llm_corrections = llm_processor.process_dataframe(validated_df, data_type)
        processing_jobs[job_id]['progress'] = 85
        
        # Calculate quality score
        quality_score = calculate_quality_score(null_stats, dup_stats, validation_stats)
        
        # Save outputs
        output_base = os.path.join(Config.OUTPUT_FOLDER)
        
        # Save cleaned data
        cleaned_path = os.path.join(output_base, 'cleaned', f'{job_id}_cleaned.csv')
        processed_df.to_csv(cleaned_path, index=False)
        
        # Also save as JSON
        cleaned_json_path = os.path.join(output_base, 'cleaned', f'{job_id}_cleaned.json')
        processed_df.to_json(cleaned_json_path, orient='records', indent=2)
        
        # Save null records
        nulls_path = os.path.join(output_base, 'nulls', f'{job_id}_nulls.csv')
        null_df.to_csv(nulls_path, index=False)
        
        # Save duplicate records
        dups_path = os.path.join(output_base, 'duplicates', f'{job_id}_duplicates.csv')
        dup_df.to_csv(dups_path, index=False)
        
        # Create QA report
        report = {
            'job_id': job_id,
            'timestamp': datetime.now().isoformat(),
            'data_type': data_type,
            'total_records': original_count,
            'clean_records': len(processed_df),
            'null_records': len(null_df),
            'duplicate_records': len(dup_df),
            'data_quality_score': quality_score,
            'null_detection': null_stats,
            'duplicate_detection': dup_stats,
            'validation': validation_stats,
            'llm_corrections': llm_corrections,
            'llm_status': llm_processor.get_status()
        }
        
        # Calculate issues by type
        issues_by_type = {}
        if null_stats.get('null_by_field'):
            for field, count in null_stats['null_by_field'].items():
                issues_by_type[f'missing_{field}'] = int(count) if hasattr(count, 'item') else count
        if validation_stats.get('issues_by_type'):
            for k, v in validation_stats['issues_by_type'].items():
                issues_by_type[k] = int(v) if hasattr(v, 'item') else v
        issues_by_type['duplicates'] = len(dup_df)
        report['issues_by_type'] = issues_by_type
        
        # Convert all numpy types to native Python types for JSON serialization
        report = convert_to_serializable(report)
        
        # Save report
        report_path = os.path.join(output_base, 'reports', f'{job_id}_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Update job status
        processing_jobs[job_id]['status'] = 'completed'
        processing_jobs[job_id]['progress'] = 100
        processing_jobs[job_id]['report'] = report
        processing_jobs[job_id]['files'] = {
            'cleaned_csv': cleaned_path,
            'cleaned_json': cleaned_json_path,
            'nulls': nulls_path,
            'duplicates': dups_path,
            'report': report_path
        }
        
        return True
        
    except Exception as e:
        processing_jobs[job_id]['status'] = 'error'
        processing_jobs[job_id]['error'] = str(e)
        return False


@app.route('/')
def index():
    """Home page with file upload."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and start processing."""
    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a CSV file.', 'error')
        return redirect(url_for('index'))
    
    # Generate job ID
    job_id = str(uuid.uuid4())[:8]
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    filepath = os.path.join(Config.UPLOAD_FOLDER, f'{job_id}_{filename}')
    file.save(filepath)
    
    # Initialize job
    processing_jobs[job_id] = {
        'id': job_id,
        'filename': filename,
        'filepath': filepath,
        'status': 'pending',
        'progress': 0,
        'created_at': datetime.now().isoformat()
    }
    
    # Process the file (synchronous for simplicity)
    process_csv(filepath, job_id)
    
    return redirect(url_for('results', job_id=job_id))


@app.route('/results/<job_id>')
def results(job_id):
    """Display processing results."""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))
    
    job = processing_jobs[job_id]
    
    if job['status'] == 'error':
        flash(f'Processing error: {job.get("error", "Unknown error")}', 'error')
        return redirect(url_for('index'))
    
    return render_template('results.html', job=job)


@app.route('/report/<job_id>')
def report(job_id):
    """Display detailed QA report."""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))
    
    job = processing_jobs[job_id]
    
    if job['status'] != 'completed':
        flash('Processing not completed', 'warning')
        return redirect(url_for('results', job_id=job_id))
    
    return render_template('report.html', job=job)


@app.route('/download/<file_type>/<job_id>')
def download(file_type, job_id):
    """Download output files."""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))
    
    job = processing_jobs[job_id]
    
    if job['status'] != 'completed':
        flash('Processing not completed', 'warning')
        return redirect(url_for('results', job_id=job_id))
    
    files = job.get('files', {})
    
    file_mapping = {
        'cleaned': files.get('cleaned_csv'),
        'cleaned_json': files.get('cleaned_json'),
        'nulls': files.get('nulls'),
        'duplicates': files.get('duplicates'),
        'report': files.get('report')
    }
    
    filepath = file_mapping.get(file_type)
    
    if not filepath or not os.path.exists(filepath):
        flash('File not found', 'error')
        return redirect(url_for('results', job_id=job_id))
    
    return send_file(filepath, as_attachment=True)


@app.route('/api/status/<job_id>')
def api_status(job_id):
    """API endpoint for job status (for AJAX polling)."""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = processing_jobs[job_id]
    
    return jsonify({
        'id': job['id'],
        'status': job['status'],
        'progress': job.get('progress', 0),
        'data_type': job.get('data_type'),
        'error': job.get('error')
    })


@app.route('/api/preview/<job_id>')
def api_preview(job_id):
    """API endpoint for data preview."""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = processing_jobs[job_id]
    
    if job['status'] != 'completed':
        return jsonify({'error': 'Processing not completed'}), 400
    
    files = job.get('files', {})
    
    # Read first 10 rows of each file
    preview = {}
    
    try:
        cleaned_df = pd.read_csv(files['cleaned_csv'])
        preview['cleaned'] = cleaned_df.head(10).to_dict('records')
        preview['cleaned_columns'] = list(cleaned_df.columns)
        
        nulls_df = pd.read_csv(files['nulls'])
        preview['nulls'] = nulls_df.head(10).to_dict('records')
        
        dups_df = pd.read_csv(files['duplicates'])
        preview['duplicates'] = dups_df.head(10).to_dict('records')
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    return jsonify(preview)


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """API endpoint for chatbot - answers questions about data quality."""
    data = request.get_json()
    question = data.get('question', '').lower().strip()
    
    if not question:
        return jsonify({'error': 'No question provided'}), 400
    
    # Get the most recent completed job for context
    recent_job = None
    for job_id, job in processing_jobs.items():
        if job.get('status') == 'completed' and job.get('report'):
            recent_job = job
            break
    
    # Generate response based on question
    answer = generate_chat_response(question, recent_job)
    
    return jsonify({'answer': answer})


def generate_chat_response(question, job):
    """Generate a response based on the question and available job data."""
    
    # If no job data available
    if not job or not job.get('report'):
        if any(word in question for word in ['score', 'quality', 'result', 'data', 'null', 'duplicate', 'issue', 'clean']):
            return "No data has been processed yet. Please upload a CSV file first, and I can help you understand the quality metrics and issues found in your data."
        
        # General data quality questions
        if 'what' in question and ('do' in question or 'can' in question):
            return "I can help you understand your data quality! Upload a CSV file and I'll analyze it for nulls, duplicates, and validation issues. Then you can ask me about the results, quality score, specific issues, and recommendations."
        
        if 'null' in question or 'missing' in question:
            return "Null/missing values are empty or undefined fields in your data. They can affect data quality and analysis. Upload your data and I'll detect and report all null values by field."
        
        if 'duplicate' in question:
            return "Duplicates are repeated records that can skew analysis. I detect duplicates based on key fields like email, domain, or company name. Upload your data to see duplicate analysis."
        
        if 'help' in question:
            return "I'm your Data Quality Assistant! I can help you: 1) Understand your data quality score, 2) Explain issues found in your data, 3) Provide recommendations for fixing data problems, 4) Answer questions about null values, duplicates, and validation. Upload a CSV to get started!"
        
        return "I'm your Data Quality Assistant. Upload a CSV file and I can help you understand the quality metrics, identify issues, and provide recommendations for improvement."
    
    report = job['report']
    
    # Quality score questions
    if 'score' in question or 'quality' in question or 'overall' in question:
        score = report.get('data_quality_score', 0)
        total = report.get('total_records', 0)
        clean = report.get('clean_records', 0)
        
        if score >= 80:
            assessment = "excellent"
            tip = "Your data is in great shape! Minor cleanup may still be beneficial."
        elif score >= 60:
            assessment = "good"
            tip = "There's room for improvement. Focus on addressing null values and duplicates."
        elif score >= 40:
            assessment = "moderate"
            tip = "Significant issues were found. Review the null and duplicate records carefully."
        else:
            assessment = "poor"
            tip = "Major data quality issues detected. Consider a thorough data cleaning process."
        
        return f"Your data quality score is {score}% ({assessment}). Out of {total} total records, {clean} are clean. {tip}"
    
    # Null/missing value questions
    if 'null' in question or 'missing' in question or 'empty' in question:
        null_count = report.get('null_records', 0)
        null_detection = report.get('null_detection', {})
        null_by_field = null_detection.get('null_by_field', {})
        
        if null_count == 0:
            return "Great news! No null or missing values were detected in your data."
        
        fields_info = ", ".join([f"{field}: {count}" for field, count in list(null_by_field.items())[:5]])
        return f"Found {null_count} records with null/missing values. Top affected fields: {fields_info}. These records have been separated and can be downloaded for review."
    
    # Duplicate questions
    if 'duplicate' in question or 'dup' in question:
        dup_count = report.get('duplicate_records', 0)
        
        if dup_count == 0:
            return "Excellent! No duplicate records were found in your data."
        
        return f"Found {dup_count} duplicate records. Duplicates were identified based on key fields like email, domain, or company name. You can download the duplicate records file to review them."
    
    # Issues/problems questions
    if 'issue' in question or 'problem' in question or 'error' in question or 'wrong' in question:
        issues = report.get('issues_by_type', {})
        
        if not issues:
            return "No significant issues were found in your data. Great job maintaining data quality!"
        
        issue_list = ", ".join([f"{k.replace('_', ' ').title()}: {v}" for k, v in list(issues.items())[:5]])
        return f"Issues found: {issue_list}. Review the detailed report for more information and recommendations."
    
    # Clean records questions
    if 'clean' in question or 'valid' in question or 'good' in question:
        clean = report.get('clean_records', 0)
        total = report.get('total_records', 0)
        percentage = round((clean / total) * 100, 1) if total > 0 else 0
        
        return f"{clean} out of {total} records ({percentage}%) are clean and valid. These records have passed all quality checks and are ready for use."
    
    # Total/count questions
    if 'total' in question or 'count' in question or 'how many' in question or 'record' in question:
        return f"Your dataset contains {report.get('total_records', 0)} total records. Clean: {report.get('clean_records', 0)}, Nulls: {report.get('null_records', 0)}, Duplicates: {report.get('duplicate_records', 0)}."
    
    # Download questions
    if 'download' in question or 'export' in question or 'get' in question:
        return "You can download: 1) Cleaned data (CSV/JSON) - records that passed all checks, 2) Null records - records with missing values, 3) Duplicate records, 4) Full QA report (JSON). Use the download section on the results page."
    
    # Recommendation questions
    if 'recommend' in question or 'suggest' in question or 'fix' in question or 'improve' in question:
        score = report.get('data_quality_score', 0)
        null_count = report.get('null_records', 0)
        dup_count = report.get('duplicate_records', 0)
        
        recommendations = []
        if null_count > 0:
            recommendations.append(f"Review and fill {null_count} records with missing values")
        if dup_count > 0:
            recommendations.append(f"Deduplicate {dup_count} duplicate records")
        if score < 80:
            recommendations.append("Consider implementing data validation rules at entry")
        
        if not recommendations:
            return "Your data quality is already excellent! Continue maintaining your data entry standards."
        
        return "Recommendations: " + "; ".join(recommendations) + "."
    
    # LLM corrections questions
    if 'correction' in question or 'standardiz' in question or 'mapping' in question:
        llm_corrections = report.get('llm_corrections', {})
        if llm_corrections:
            mappings = len(llm_corrections.get('job_mappings', []))
            industry = len(llm_corrections.get('industry_standardizations', []))
            company = len(llm_corrections.get('company_standardizations', []))
            return f"LLM processed: {mappings} job title mappings, {industry} industry standardizations, {company} company name standardizations. View the detailed report for specifics."
        return "No LLM corrections were applied to this dataset."
    
    # Default response
    return f"Your data has a quality score of {report.get('data_quality_score', 0)}%. Ask me about: quality score, null values, duplicates, issues, clean records, recommendations, or downloads."


if __name__ == '__main__':
    app.run(debug=Config.DEBUG, host='0.0.0.0', port=5000)
