from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import transforms
from timm import create_model
from transformers import AutoImageProcessor, SwinForImageClassification
import io
import os
import gdown
import tempfile

app = Flask(__name__)
CORS(app)

# Device configuration - Render doesn't have GPU by default
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Google Drive File IDs for your models
DRIVE_MODEL_CONFIG = {
    'Kidney': '1mLwx93Qykv4O3dpn1YAAlbouDmz8WBok',
    'Liver': '1mfHCvxBo3QJDCZ86e0vu69LTZLnJ1Y2A',
    'Pancreas': '1HwODXOTy0SO3DTJ2qRuU9CR5_1bOoJ9p', 
    'Lungs': '1xyzk0BKOQ6tz6AHHm8fgpThNpKj2HUg1'
}

# Class names for each organ
CLASS_NAMES = {
    'Kidney': ['Cyst', 'Normal', 'Stone', 'Tumor'],
    'Liver': ['ballooning', 'fibrosis', 'inflammation', 'steatosis'],
    'Pancreas': ['normal', 'pancreatic_tumor'],
    'Lungs': ['Healthy', 'Pneumonia', 'Tuberculosis', 'COVID-19']
}

# Global variable to store loaded models
MODELS = {}

def download_model_if_missing(drive_id, model_filename):
    """Downloads the model from Google Drive if it doesn't exist locally."""
    model_path = os.path.join(tempfile.gettempdir(), model_filename)
    
    if not os.path.exists(model_path):
        print(f"📥 Downloading {model_filename} from Google Drive...")
        try:
            gdown.download(id=drive_id, output=model_path, quiet=False)
            print(f"✅ {model_filename} download complete.")
        except Exception as e:
            print(f"❌ Error downloading {model_filename}: {e}")
            raise e
    else:
        print(f"✅ {model_filename} already exists. Skipping download.")
    
    return model_path

def load_all_models():
    """Load all models at application startup"""
    global MODELS
    
    print("🔄 Starting model loading process...")
    
    # Download and load Kidney model
    try:
        kidney_path = download_model_if_missing(DRIVE_MODEL_CONFIG['Kidney'], 'kidney_model.pth')
        MODEL_NAME = 'swin_base_patch4_window7_224'
        model = create_model(MODEL_NAME, pretrained=True)
        num_features = model.head.fc.in_features
        model.head.fc = nn.Linear(num_features, len(CLASS_NAMES['Kidney']))
        model.load_state_dict(torch.load(kidney_path, map_location=device))
        model.to(device)
        model.eval()
        MODELS['Kidney'] = model
        print("✅ Kidney model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading Kidney model: {e}")
        MODELS['Kidney'] = None

    # Download and load Liver model
    try:
        liver_path = download_model_if_missing(DRIVE_MODEL_CONFIG['Liver'], 'liver_model.pth')
        MODEL_NAME = 'swin_tiny_patch4_window7_224'
        model = create_model(MODEL_NAME, pretrained=True, num_classes=4)
        model.load_state_dict(torch.load(liver_path, map_location=device))
        model.to(device)
        model.eval()
        MODELS['Liver'] = model
        print("✅ Liver model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading Liver model: {e}")
        MODELS['Liver'] = None

    # Download and load Pancreas model
    try:
        pancreas_path = download_model_if_missing(DRIVE_MODEL_CONFIG['Pancreas'], 'pancreas_model.pt')
        MODEL_NAME = "microsoft/swin-base-patch4-window7-224"
        processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        model = SwinForImageClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(CLASS_NAMES['Pancreas']),
            ignore_mismatched_sizes=True
        )
        checkpoint = torch.load(pancreas_path, map_location=device)
        
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        else:
            model = checkpoint
        
        model.to(device)
        model.eval()
        MODELS['Pancreas'] = (processor, model)
        print("✅ Pancreas model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading Pancreas model: {e}")
        MODELS['Pancreas'] = (None, None)

    # Download and load Lungs model
    try:
        lungs_path = download_model_if_missing(DRIVE_MODEL_CONFIG['Lungs'], 'lungs_model.pth')
        MODEL_NAME = 'swin_base_patch4_window7_224'
        model = create_model(MODEL_NAME, pretrained=True)
        num_features = model.head.fc.in_features
        model.head.fc = nn.Linear(num_features, len(CLASS_NAMES['Lungs']))
        
        checkpoint = torch.load(lungs_path, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(device)
        model.eval()
        MODELS['Lungs'] = model
        print("✅ Lungs model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading Lungs model: {e}")
        MODELS['Lungs'] = None

    print("\n🎯 Model Loading Summary:")
    for organ, model in MODELS.items():
        if organ == 'Pancreas':
            status = "✅ Loaded" if model[1] is not None else "❌ Failed"
        else:
            status = "✅ Loaded" if model is not None else "❌ Failed"
        print(f"   {organ}: {status}")

# Load models when the application starts
load_all_models()

# Image transforms
def get_transforms(organ):
    if organ == 'Liver':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

# Prediction routes
@app.route('/predict', methods=['POST'])
def predict():
    try:
        organ = request.form.get('organ')
        image_file = request.files.get('image')
        
        if not organ or not image_file:
            return jsonify({'error': 'Missing organ type or image'}), 400
        
        if organ not in MODELS:
            return jsonify({'error': 'Invalid organ type'}), 400
        
        if organ == 'Pancreas':
            if MODELS[organ][1] is None:
                return jsonify({'error': 'Pancreas model failed to load'}), 500
        else:
            if MODELS[organ] is None:
                return jsonify({'error': f'{organ} model failed to load'}), 500
        
        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
        
        if organ == 'Pancreas':
            return predict_pancreas(image)
        else:
            return predict_other_organs(organ, image)
            
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

def predict_pancreas(image):
    processor, model = MODELS['Pancreas']
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
        confidence, predicted = torch.max(probs, 1)
    
    predicted_class_idx = predicted.item()
    confidence_score = confidence.item()
    predicted_class = CLASS_NAMES['Pancreas'][predicted_class_idx]
    all_probs = probs[0].cpu().numpy().tolist()
    
    return jsonify({
        'organ': 'Pancreas',
        'prediction': predicted_class,
        'confidence': confidence_score,
        'all_predictions': all_probs,
        'class_names': CLASS_NAMES['Pancreas'],
        'predicted_class_index': predicted_class_idx
    })

def predict_other_organs(organ, image):
    model = MODELS[organ]
    transform = get_transforms(organ)
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    predicted_class_idx = predicted.item()
    confidence_score = confidence.item()
    predicted_class = CLASS_NAMES[organ][predicted_class_idx]
    all_probs = probs[0].cpu().numpy().tolist()
    
    return jsonify({
        'organ': organ,
        'prediction': predicted_class,
        'confidence': confidence_score,
        'all_predictions': all_probs,
        'class_names': CLASS_NAMES[organ],
        'predicted_class_index': predicted_class_idx
    })

# Health check route
@app.route('/health', methods=['GET'])
def health_check():
    model_status = {}
    for organ in MODELS:
        if organ == 'Pancreas':
            model_status[organ] = MODELS[organ][1] is not None
        else:
            model_status[organ] = MODELS[organ] is not None
    
    return jsonify({
        'status': 'healthy', 
        'device': str(device),
        'models_loaded': model_status
    })

@app.route('/reload-models', methods=['POST'])
def reload_models():
    try:
        load_all_models()
        return jsonify({'message': 'Models reloaded successfully'})
    except Exception as e:
        return jsonify({'error': f'Failed to reload models: {str(e)}'}), 500

# Root route
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': '✅ Medical Image Classification API is running successfully!',
        'available_organs': list(MODELS.keys()),
        'device': str(device)
    })

if __name__ == '__main__':
    # Use Render's PORT environment variable, default to 5000 for local development
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀 Starting Flask server on port {port}")
    print(f"📱 Device: {device}")
    app.run(host='0.0.0.0', port=port, debug=False)  # debug=False for production