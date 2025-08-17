import React, { useRef } from 'react';
import { Upload, RefreshCw, ImageIcon } from 'lucide-react';
import { validateImageFile } from '../utils/imagePreprocessing';

const ImageUploader = ({ 
  imagePreview, 
  onImageUpload, 
  onReset, 
  isProcessing, 
  modelLoaded 
}) => {
  const fileInputRef = useRef(null);

  const handleFileSelect = (event) => {
    const file = event.target.files[0];
    if (file) {
      try {
        validateImageFile(file);
        onImageUpload(file);
      } catch (error) {
        alert(error.message);
      }
    }
  };

  return (
    <div className="bg-white rounded-xl shadow-lg p-6">
      <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center">
        <Upload className="mr-2" />
        Image Input & Preprocessing
      </h2>
      
      <div className="mb-4 p-3 bg-blue-50 rounded-lg">
        <p className="text-sm text-blue-800">
          <strong>Model Status:</strong> {modelLoaded ? '✅ Loaded' : '🔄 Loading...'}
        </p>
        <p className="text-sm text-blue-600">
          Input: 224×224×3 RGB | Architecture: Multi-task CNN
        </p>
      </div>
      
      {!imagePreview ? (
        <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors">
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileSelect}
            accept="image/*"
            className="hidden"
          />
          <ImageIcon className="mx-auto h-12 w-12 text-gray-400 mb-4" />
          <p className="text-gray-600 mb-4">
            Upload an image for CNN-based analysis
          </p>
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={!modelLoaded}
            className="bg-blue-500 hover:bg-blue-600 disabled:bg-gray-400 text-white px-6 py-2 rounded-lg transition-colors"
          >
            {modelLoaded ? 'Choose Image' : 'Loading Model...'}
          </button>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="relative">
            <img
              src={imagePreview}
              alt="Preview"
              className="w-full h-64 object-cover rounded-lg shadow-md"
            />
            <button
              onClick={onReset}
              className="absolute top-2 right-2 bg-red-500 hover:bg-red-600 text-white p-2 rounded-full transition-colors"
            >
              <RefreshCw className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default ImageUploader;