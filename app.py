from flask import Flask, render_template, request, redirect, url_for, flash, session
import pdfplumber
import re
import joblib
import sib_api_v3_sdk
from sib_api_v3_sdk.rest import ApiException
from pprint import pprint

app = Flask(__name__)
app.secret_key = '#API SECRET KEY'
API_KEY = "#API KEY HERE"

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/process', methods=['POST', 'GET'])
def process():
    try:
        if request.method == 'POST':
            jd_text = request.form['jd_text']
            company_name = request.form['company_name']
            session['company_name'] = company_name  # Store company name in session

            uploaded_resumes = request.files.getlist('resumes')

            if not uploaded_resumes or not jd_text:
                flash("Please upload resumes and paste job description!", "warning")
                return redirect(url_for('index'))

            resume_texts = extract_resume_text(uploaded_resumes)
            selected_candidates = []
            not_selected_candidates = []

            for resume_name, resume_text, email in resume_texts:
                match, pred_job_desc = get_match_percentage_test(resume_text)
                if pred_job_desc == int(jd_text) and match > 50:
                    selected_candidates.append({"name": resume_name, "email": email})
                else:
                    not_selected_candidates.append({"name": resume_name, "email": email})

            return render_template('results.html', selected_candidates=selected_candidates, not_selected_candidates=not_selected_candidates)
        
        elif request.method == 'GET' and request.args.get('send_emails'):
            # Ensure we're receiving the selected candidates as email list
            selected_candidates_emails = request.args.getlist('selected_candidates[]')
            company_name = session.get('company_name')  # Retrieve company name from session

            if company_name and selected_candidates_emails:
                results = send_emails(selected_candidates_emails, company_name)
                return {'status': 'success', 'message': results}
            else:
                return {'status': 'error', 'message': 'Invalid request data'}

    except Exception as e:
        return {'status': 'error', 'message': f'Error: {str(e)}'}

def extract_email(resume_text):
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", resume_text)
    return email_match.group(0) if email_match else "Email not found"

def extract_resume_text(uploaded_files):
    resumes_text = []
    for uploaded_file in uploaded_files:
        try:
            with pdfplumber.open(uploaded_file) as pdf:
                pages = pdf.pages
                resume_text = "\n".join(page.extract_text() for page in pages)
                email = extract_email(resume_text)
                resumes_text.append((uploaded_file.filename, resume_text, email))
        except Exception as e:
            print(f"Error reading resume: {uploaded_file.filename}")
    return resumes_text

def get_match_percentage_test(resume_text):
    loaded_vectorizer = joblib.load('word_vectorizer.pkl')
    transformed_text = loaded_vectorizer.transform([resume_text])
    loaded_model = joblib.load('OneVsRestClassifier_model.pkl')
    yp_proba = loaded_model.predict_proba(transformed_text)
    predicted_class = loaded_model.predict(transformed_text)[0]
    confidence = yp_proba[0][predicted_class]
    print(predicted_class)
    return confidence * 100, predicted_class

def send_email(api_key, recipient_email, subject, sender_name, sender_email, html_content):
    """
    Sends a transactional email using Brevo's API.
    """
    configuration = sib_api_v3_sdk.Configuration()
    configuration.api_key['api-key'] = api_key

    api_instance = sib_api_v3_sdk.TransactionalEmailsApi(sib_api_v3_sdk.ApiClient(configuration))

    send_smtp_email = sib_api_v3_sdk.SendSmtpEmail(
        subject=subject,
        html_content=html_content,
        sender={"name": sender_name, "email": sender_email},
        to=[{"email": recipient_email}]
    )

    try:
        api_response = api_instance.send_transac_email(send_smtp_email)
        pprint(api_response)
        return True
    except ApiException as e:
        print(f"Exception when calling TransactionalEmailsApi->send_transac_email: {e}")
        return False

def send_emails(selected_candidates_emails, company_name):
    subject = f"Congratulations from {company_name}!"
    sender_name = company_name
    sender_email = "sender_name@gmail.com"  # Replace with your sender email
    message = "<p>Congratulations! Based on your qualifications, you've been shortlisted for the next round. We will contact you with further details.</p>"

    results = []
    for email in selected_candidates_emails:
        if not send_email(API_KEY, email, subject, sender_name, sender_email, message):
            results.append(f"Failed to send email to {email}")
        else:
            results.append(f"Successfully sent email to {email}")
    return results


if __name__ == '__main__':
    app.run(debug=True)
