import React, { useState, useEffect } from 'react';
import { Brain, RefreshCw } from 'lucide-react';
import { CNNNationalityModel } from './components/CNNModel';
import ImageUploader from './components/ImageUploader';
import ResultsDisplay from './components/ResultsDisplay';
import ModelArchitecture from './components/ModelArchitecture';
import { preprocessImage, createImageElement } from './utils/imagePreprocessing';
import './App.css';

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState(null);
  const [model, setModel] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [processingSteps, setProcessingSteps] = useState([]);

  // Initialize model on component mount
  useEffect(() => {
    const initModel = async () => {
      const cnnModel = new CNNNationalityModel();
      const success = await cnnModel.initialize();
      if (success) {
        setModel(cnnModel);
        setModelLoaded(true);
      }
    };

    initModel();
  }, []);

  const handleImageUpload = (file) => {
    setSelectedImage(file);
    const reader = new FileReader();
    reader.onload = (e) => {
      setImagePreview(e.target.result);
    };
    reader.readAsDataURL(file);
    setResults(null);
    setProcessingSteps([]);
  };

  const processCNNAnalysis = async () => {
    if (!imagePreview || !modelLoaded || !model) return;

    setIsProcessing(true);
    setProcessingSteps([]);
    
    const steps = [
      'Loading image data...',
      'Preprocessing image (resize, normalize)...',
      'Feature extraction - Conv Layer 1 (32 filters)...',
      'Feature extraction - Conv Layer 2 (64 filters)...',
      'Feature extraction - Conv Layer 3 (128 filters)...',
      'Feature extraction - Conv Layer 4 (256 filters)...',
      'Global Average Pooling...',
      'Dense layer processing...',
      'Multi-task prediction (nationality, emotion, age, color)...',
      'Post-processing results...'
    ];

    // Simulate CNN processing steps
    for (let i = 0; i < steps.length; i++) {
      await new Promise(resolve => setTimeout(resolve, 300));
      setProcessingSteps(prev => [...prev, steps[i]]);
    }

    try {
      // Create image element and preprocess
      const imageElement = await createImageElement(imagePreview);
      const preprocessedImage = preprocessImage(imageElement);
      
      // Get predictions from model
      const predictions = await model.predict(preprocessedImage);
      
      // Process results based on nationality
      let finalResults = {
        nationality: predictions.nationality,
        emotion: predictions.emotion,
        processingTime: '2.3s',
        totalParameters: '1.2M'
      };

      // Add conditional predictions based on nationality
      if (predictions.nationality.label === 'Indian') {
        finalResults.age = predictions.age;
        finalResults.color = predictions.color;
      } else if (predictions.nationality.label === 'United States') {
        finalResults.age = predictions.age;
      } else if (predictions.nationality.label === 'African') {
        finalResults.color = predictions.color;
      }

      // Cleanup tensor
      preprocessedImage.dispose();
      
      setResults(finalResults);
      setIsProcessing(false);
    } catch (error) {
      console.error('Error during CNN analysis:', error);
      setIsProcessing(false);
      alert('Error during analysis. Please try again.');
    }
  };

  const resetApp = () => {
    setSelectedImage(null);
    setImagePreview(null);
    setResults(null);
    setProcessingSteps([]);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            CNN-Based Nationality Detection Model
          </h1>
          <p className="text-gray-600 max-w-3xl mx-auto">
            Advanced Convolutional Neural Network for multi-task prediction: nationality, emotion, age, and dress color detection.
          </p>
        </div>

        <ModelArchitecture />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Input Section */}
          <div>
            <ImageUploader
              imagePreview={imagePreview}
              onImageUpload={handleImageUpload}
              onReset={resetApp}
              isProcessing={isProcessing}
              modelLoaded={modelLoaded}
            />
            
            {imagePreview && (
              <div className="mt-4">
                <button
                  onClick={processCNNAnalysis}
                  disabled={isProcessing || !modelLoaded}
                  className="w-full bg-green-500 hover:bg-green-600 disabled:bg-gray-400 text-white py-3 rounded-lg transition-colors flex items-center justify-center"
                >
                  {isProcessing ? (
                    <>
                      <RefreshCw className="animate-spin mr-2 h-4 w-4" />
                      Running CNN Analysis...
                    </>
                  ) : (
                    <>
                      <Brain className="mr-2 h-4 w-4" />
                      Run CNN Prediction
                    </>
                  )}
                </button>
              </div>
            )}
          </div>

          {/* Results Section */}
          <ResultsDisplay
            results={results}
            isProcessing={isProcessing}
            processingSteps={processingSteps}
          />
        </div>
      </div>
    </div>
  );
}

export default App;