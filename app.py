from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
import os
from predict import predict_image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file uploaded')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No file selected')
        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Make prediction
            predicted_class, confidence, recommendation = predict_image(file_path)
            
            return render_template('index.html', 
                                 prediction=predicted_class,
                                 confidence=f'{confidence:.2f}',
                                 recommendation=recommendation,
                                 image_path=f'uploads/{filename}')
    
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)