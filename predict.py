#!/usr/bin/env python3
"""
Command line interface for dog breed prediction
"""

import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference.predict import DogBreedPredictor, load_predictor
from utils.visualizations import visualize_prediction_results
import cv2
import numpy as np
from PIL import Image
import json
from typing import List

def predict_image(image_path: str, model_checkpoint: str = None, 
                  use_tta: bool = False, top_k: int = 5):
    """Predict breed for a single image"""
    # Load predictor
    predictor = load_predictor(model_checkpoint)
    
    # Predict
    result = predictor.predict(image_path, use_tta=use_tta)
    
    # Display results
    print(f"\nImage: {os.path.basename(image_path)}")
    print("=" * 50)
    
    for i, (breed, prob) in enumerate(result['predictions'][:top_k], 1):
        print(f"{i}. {breed}: {prob:.2%}")
    
    return result

def predict_directory(directory: str, model_checkpoint: str = None,
                     batch_size: int = 32, output_file: str = None):
    """Predict breeds for all images in directory"""
    # Load predictor
    predictor = load_predictor(model_checkpoint)
    
    # Get image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"No images found in {directory}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Predict in batches
    results = predictor.predict_batch(image_files, batch_size=batch_size)
    
    # Save results if output file specified
    if output_file:
        predictor.save_predictions(results, output_file)
        
        # Also save summary
        summary_file = os.path.splitext(output_file)[0] + '_summary.txt'
        report = predictor.create_confidence_report(results)
        with open(summary_file, 'w') as f:
            f.write(report)
        print(f"Summary saved to {summary_file}")
    
    return results

def webcam_prediction(model_checkpoint: str = None, top_k: int = 3):
    """Real-time prediction from webcam"""
    import cv2
    
    # Load predictor
    predictor = load_predictor(model_checkpoint)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Press 'q' to quit, 's' to save prediction")
    
    while True:
        # Capture frame
        ret, frame = cap.read()
        if not ret:
            break
        
        # Make prediction
        try:
            result = predictor.predict(frame, use_tta=False)
            
            # Display predictions on frame
            y_offset = 30
            for i, (breed, prob) in enumerate(result['predictions'][:top_k], 1):
                text = f"{i}. {breed}: {prob:.1%}"
                cv2.putText(frame, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += 30
            
            # Display top prediction larger
            top_breed, top_prob = result['predictions'][0]
            cv2.putText(frame, f"Top: {top_breed} ({top_prob:.1%})", 
                       (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        except Exception as e:
            cv2.putText(frame, f"Error: {str(e)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display frame
        cv2.imshow('Dog Breed Identifier - Webcam', frame)
        
        # Check for key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame and prediction
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"webcam_capture_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved capture to {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

def create_prediction_demo(images_dir: str, model_checkpoint: str = None):
    """Create a demo with sample predictions"""
    import matplotlib.pyplot as plt
    
    # Load predictor
    predictor = load_predictor(model_checkpoint)
    
    # Get sample images
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png']:
        image_files.extend([f for f in os.listdir(images_dir) if f.endswith(ext)])
    
    if len(image_files) > 10:
        import random
        image_files = random.sample(image_files, 10)
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, img_file in enumerate(image_files):
        if i >= len(axes):
            break
        
        img_path = os.path.join(images_dir, img_file)
        
        try:
            # Load and display image
            img = Image.open(img_path)
            axes[i].imshow(img)
            axes[i].axis('off')
            
            # Make prediction
            result = predictor.predict(img_path, use_tta=True)
            top_breed, top_prob = result['predictions'][0]
            
            # Add prediction as title
            axes[i].set_title(f"{top_breed}\n({top_prob:.1%})", fontsize=9)
        
        except Exception as e:
            axes[i].text(0.5, 0.5, f"Error: {str(e)}", 
                        ha='center', va='center', fontsize=8)
            axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(len(image_files), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Dog Breed Identification Demo', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # Save demo
    demo_file = "prediction_demo.png"
    plt.savefig(demo_file, dpi=300, bbox_inches='tight')
    print(f"Demo saved to {demo_file}")

def main():
    parser = argparse.ArgumentParser(description='Dog Breed Identification CLI')
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Predict single image
    predict_parser = subparsers.add_parser('predict', help='Predict breed from image')
    predict_parser.add_argument('image', help='Path to image file')
    predict_parser.add_argument('--model', help='Path to model checkpoint')
    predict_parser.add_argument('--tta', action='store_true', help='Use Test Time Augmentation')
    predict_parser.add_argument('--top-k', type=int, default=5, help='Number of top predictions')
    
    # Predict directory
    dir_parser = subparsers.add_parser('predict-dir', help='Predict breeds for directory')
    dir_parser.add_argument('directory', help='Directory containing images')
    dir_parser.add_argument('--model', help='Path to model checkpoint')
    dir_parser.add_argument('--batch-size', type=int, default=32, help='Batch size for prediction')
    dir_parser.add_argument('--output', help='Output JSON file for results')
    
    # Webcam prediction
    webcam_parser = subparsers.add_parser('webcam', help='Real-time prediction from webcam')
    webcam_parser.add_argument('--model', help='Path to model checkpoint')
    webcam_parser.add_argument('--top-k', type=int, default=3, help='Number of top predictions')
    
    # Demo
    demo_parser = subparsers.add_parser('demo', help='Create prediction demo')
    demo_parser.add_argument('--images-dir', default='./data/samples', help='Directory with sample images')
    demo_parser.add_argument('--model', help='Path to model checkpoint')
    
    # Web server
    server_parser = subparsers.add_parser('server', help='Start web server')
    server_parser.add_argument('--host', default='0.0.0.0', help='Host address')
    server_parser.add_argument('--port', type=int, default=5000, help='Port number')
    server_parser.add_argument('--model', help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    if args.command == 'predict':
        predict_image(args.image, args.model, args.tta, args.top_k)
    
    elif args.command == 'predict-dir':
        predict_directory(args.directory, args.model, args.batch_size, args.output)
    
    elif args.command == 'webcam':
        from datetime import datetime
        webcam_prediction(args.model, args.top_k)
    
    elif args.command == 'demo':
        create_prediction_demo(args.images_dir, args.model)
    
    elif args.command == 'server':
        from inference.web_inference import run_server
        run_server(host=args.host, port=args.port)
    
    else:
        parser.print_help()

if __name__ == '__main__':
    main()