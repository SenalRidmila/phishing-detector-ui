import pandas as pd
import numpy as np
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import re
import os
import warnings
import gradio as gr
import spaces  # <--- 1. Import spaces

warnings.filterwarnings('ignore')

# Dataset load kireema
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, 'phishing_data.csv')

df = pd.read_csv(csv_path)

features_to_use = [
    'having_IPhaving_IP_Address', 'Shortining_Service', 'having_At_Symbol', 
    'double_slash_redirecting', 'Prefix_Suffix', 'having_Sub_Domain', 
    'SSLfinal_State', 'HTTPS_token', 'Favicon'
]
actual_features = [col for col in features_to_use if col in df.columns]
X = df[actual_features]
y = df['Result']

# Model training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

@spaces.GPU  # <--- 2. Me line eka add karanna
def check_url_phishing(url):
    if not url or not url.strip():
        return "❌ Please enter a valid URL."
    
    if not url.startswith('http://') and not url.startswith('https://'):
        url_to_parse = 'http://' + url
    else:
        url_to_parse = url

    parsed = urlparse(url_to_parse)
    domain = parsed.netloc

    having_ip = -1 if re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$', domain) else 1
    short_services = ['bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 'is.gd', 't.co']
    shortening = -1 if any(s in domain for s in short_services) else 1
    
    if having_ip == -1:
        return "⚠️ Phishing Detected: IP Address found in domain!"
    if shortening == -1:
        return "⚠️ Phishing Detected: Known URL Shortener service found!"

    having_at = -1 if '@' in url else 1
    double_slash = -1 if url.rfind('//') > 7 else 1
    prefix_suffix = -1 if '-' in domain else 1
    
    temp_domain = domain.replace('www.', '')
    dots = temp_domain.count('.')
    sub_domain = 1 if dots == 1 else (0 if dots == 2 else -1)
    ssl_state = -1 if parsed.scheme != 'https' or prefix_suffix == -1 else 1
    https_token = -1 if 'https' in domain else 1
    favicon = 1

    extracted = {
        'having_IPhaving_IP_Address': having_ip, 'Shortining_Service': shortening,
        'having_At_Symbol': having_at, 'double_slash_redirecting': double_slash,
        'Prefix_Suffix': prefix_suffix, 'having_Sub_Domain': sub_domain,
        'SSLfinal_State': ssl_state, 'HTTPS_token': https_token, 'Favicon': favicon
    }

    feature_vector = [extracted[col] for col in actual_features]
    
    url_df = pd.DataFrame([feature_vector], columns=actual_features)
    prediction = model.predict(url_df)
    
    if prediction[0] == -1: 
        return "⚠️ Warning: This URL is classified as PHISHING by the AI Model!"
    else:
        return "✅ Safe: This URL appears to be LEGITIMATE."

demo = gr.Interface(
    fn=check_url_phishing,
    inputs=gr.Textbox(label="Enter URL to Scan", placeholder="https://example.com"),
    outputs=gr.Textbox(label="Scan Result"),
    title="AI-Powered Phishing URL Detector",
    description="Enter any website link below to check if it is safe or a phishing threat."
)

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860)