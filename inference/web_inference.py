import torch
import numpy as np
from PIL import Image
import io
import base64
from flask import Flask, request, jsonify, render_template
import cv2
import os
from typing import Dict, Any
import json

# Try to import predictor
try:
    from .predict import DogBreedPredictor, load_predictor
except ImportError:
    from predict import DogBreedPredictor, load_predictor

app = Flask(__name__)
predictor = None

def initialize_predictor():
    """Initialize the predictor"""
    global predictor
    
    try:
        # Try to load from checkpoints
        predictor = load_predictor()
        print("Predictor initialized successfully")
    except Exception as e:
        print(f"Error initializing predictor: {e}")
        predictor = None

@app.before_first_request
def before_first_request():
    """Initialize predictor before first request"""
    initialize_predictor()

def preprocess_image_base64(image_base64: str) -> np.ndarray:
    """Convert base64 image to numpy array"""
    # Remove data URL prefix if present
    if ',' in image_base64:
        image_base64 = image_base64.split(',')[1]
    
    # Decode base64
    image_data = base64.b64decode(image_base64)
    image = Image.open(io.BytesIO(image_data))
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    return np.array(image)

@app.route('/')
def index():
    """Render web interface"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    if predictor is None:
        return jsonify({'error': 'Predictor not initialized'}), 500
    
    try:
        # Get image from request
        if 'image' in request.files:
            # File upload
            file = request.files['image']
            image_data = file.read()
            image = Image.open(io.BytesIO(image_data))
        elif 'image' in request.json:
            # Base64 encoded image
            image_base64 = request.json['image']
            image = preprocess_image_base64(image_base64)
        elif 'image_url' in request.json:
            # Image URL
            import requests
            from io import BytesIO
            
            response = requests.get(request.json['image_url'])
            image = Image.open(BytesIO(response.content))
        else:
            return jsonify({'error': 'No image provided'}), 400
        
        # Get parameters
        top_k = request.json.get('top_k', 5) if request.json else 5
        use_tta = request.json.get('use_tta', False) if request.json else False
        
        # Make prediction
        result = predictor.predict(image, use_tta=use_tta)
        
        # Format response
        response_data = {
            'success': True,
            'predictions': [
                {'breed': breed, 'confidence': float(confidence)}
                for breed, confidence in result['predictions'][:top_k]
            ],
            'top_prediction': {
                'breed': result['predictions'][0][0],
                'confidence': float(result['predictions'][0][1])
            }
        }
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict_batch', methods=['POST'])
def api_predict_batch():
    """API endpoint for batch prediction"""
    if predictor is None:
        return jsonify({'error': 'Predictor not initialized'}), 500
    
    try:
        # Get images from request
        files = request.files.getlist('images')
        
        if not files:
            return jsonify({'error': 'No images provided'}), 400
        
        # Process each image
        results = []
        for file in files:
            image_data = file.read()
            image = Image.open(io.BytesIO(image_data))
            
            result = predictor.predict(image)
            results.append({
                'filename': file.filename,
                'predictions': [
                    {'breed': breed, 'confidence': float(confidence)}
                    for breed, confidence in result['predictions']
                ]
            })
        
        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def api_health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if predictor is not None else 'unhealthy',
        'model_loaded': predictor is not None
    })

@app.route('/api/model_info', methods=['GET'])
def api_model_info():
    """Get model information"""
    if predictor is None:
        return jsonify({'error': 'Predictor not initialized'}), 500
    
    return jsonify({
        'num_classes': len(predictor.class_names),
        'classes': predictor.class_names[:10],  # First 10 classes
        'device': str(predictor.device),
        'top_k': predictor.top_k,
        'use_tta': predictor.use_tta
    })

def create_web_interface():
    """Create HTML template for web interface"""
    html_template = '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dog Breed Identifier</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
            }
            .upload-area {
                border: 2px dashed #ccc;
                border-radius: 10px;
                padding: 40px;
                text-align: center;
                margin: 20px 0;
            }
            .upload-area.dragover {
                border-color: #007bff;
                background-color: #f0f8ff;
            }
            #preview {
                max-width: 300px;
                max-height: 300px;
                margin: 20px auto;
                display: none;
            }
            .results {
                margin-top: 30px;
                padding: 20px;
                background-color: #f8f9fa;
                border-radius: 5px;
            }
            .prediction {
                margin: 10px 0;
                padding: 10px;
                background-color: white;
                border-radius: 5px;
            }
            .confidence-bar {
                height: 20px;
                background-color: #e9ecef;
                border-radius: 10px;
                margin-top: 5px;
                overflow: hidden;
            }
            .confidence-fill {
                height: 100%;
                background-color: #007bff;
                border-radius: 10px;
                transition: width 0.5s;
            }
        </style>
    </head>
    <body>
        <h1>🐶 Dog Breed Identifier</h1>
        
        <div class="upload-area" id="uploadArea">
            <p>Drag & drop an image here, or click to select</p>
            <input type="file" id="fileInput" accept="image/*" style="display: none;">
            <button onclick="document.getElementById('fileInput').click()">Select Image</button>
        </div>
        
        <img id="preview" alt="Preview">
        
        <div>
            <label>
                <input type="checkbox" id="useTTA">
                Use Test Time Augmentation (slower but more accurate)
            </label>
        </div>
        
        <button onclick="predict()" style="padding: 10px 20px; font-size: 16px;">
            Identify Breed
        </button>
        
        <div class="results" id="results" style="display: none;">
            <h3>Predictions:</h3>
            <div id="predictions"></div>
        </div>
        
        <script>
            const uploadArea = document.getElementById('uploadArea');
            const fileInput = document.getElementById('fileInput');
            const preview = document.getElementById('preview');
            const results = document.getElementById('results');
            
            // Drag and drop
            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.classList.add('dragover');
            });
            
            uploadArea.addEventListener('dragleave', () => {
                uploadArea.classList.remove('dragover');
            });
            
            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.classList.remove('dragover');
                
                if (e.dataTransfer.files.length) {
                    fileInput.files = e.dataTransfer.files;
                    previewImage(e.dataTransfer.files[0]);
                }
            });
            
            // File input change
            fileInput.addEventListener('change', (e) => {
                if (e.target.files.length) {
                    previewImage(e.target.files[0]);
                }
            });
            
            function previewImage(file) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    preview.src = e.target.result;
                    preview.style.display = 'block';
                    results.style.display = 'none';
                };
                reader.readAsDataURL(file);
            }
            
            async function predict() {
                const file = fileInput.files[0];
                if (!file) {
                    alert('Please select an image first');
                    return;
                }
                
                const useTTA = document.getElementById('useTTA').checked;
                
                // Show loading
                results.style.display = 'block';
                results.innerHTML = '<p>Analyzing image...</p>';
                
                // Prepare form data
                const formData = new FormData();
                formData.append('image', file);
                
                // Make request
                try {
                    const response = await fetch('/api/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        displayPredictions(data.predictions);
                    } else {
                        results.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                    }
                } catch (error) {
                    results.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
                }
            }
            
            function displayPredictions(predictions) {
                let html = '<h3>Predictions:</h3>';
                
                predictions.forEach(pred => {
                    const percent = (pred.confidence * 100).toFixed(1);
                    html += `
                        <div class="prediction">
                            <strong>${pred.breed}</strong>
                            <div>${percent}% confident</div>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${percent}%"></div>
                            </div>
                        </div>
                    `;
                });
                
                results.innerHTML = html;
            }
        </script>
    </body>
    </html>
    '''
    
    # Create templates directory if it doesn't exist
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    os.makedirs(templates_dir, exist_ok=True)
    
    # Write HTML template
    template_path = os.path.join(templates_dir, 'index.html')
    with open(template_path, 'w') as f:
        f.write(html_template)
    
    return template_path

def run_server(host='0.0.0.0', port=5000, debug=True):
    """Run the web server"""
    # Create web interface
    create_web_interface()
    
    print(f"Starting Dog Breed Identifier server on http://{host}:{port}")
    print("Press Ctrl+C to stop")
    
    app.run(host=host, port=port, debug=debug)

if __name__ == '__main__':
    # Initialize predictor
    initialize_predictor()
    
    # Run server
    run_server()metr