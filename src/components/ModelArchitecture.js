import React from 'react';
import { Brain, Layers, Activity, ImageIcon } from 'lucide-react';

const ModelArchitecture = () => {
  return (
    <>
      {/* Model Info Header */}
      <div className="bg-gradient-to-r from-purple-100 to-blue-100 rounded-lg p-4 mb-6">
        <h3 className="text-lg font-semibold text-gray-800 mb-2 flex items-center">
          <Brain className="mr-2 text-purple-600" />
          CNN Model Architecture
        </h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
          <div className="text-center">
            <Layers className="mx-auto text-blue-600 mb-1" />
            <p className="font-medium">8 Layers</p>
            <p className="text-gray-600">Conv + Dense</p>
          </div>
          <div className="text-center">
            <Activity className="mx-auto text-green-600 mb-1" />
            <p className="font-medium">Multi-task</p>
            <p className="text-gray-600">4 Outputs</p>
          </div>
          <div className="text-center">
            <ImageIcon className="mx-auto text-orange-600 mb-1" />
            <p className="font-medium">224x224</p>
            <p className="text-gray-600">Input Size</p>
          </div>
          <div className="text-center">
            <Brain className="mx-auto text-red-600 mb-1" />
            <p className="font-medium">1.2M</p>
            <p className="text-gray-600">Parameters</p>
          </div>
        </div>
      </div>

      {/* Technical Details */}
      <div className="bg-white rounded-xl shadow-lg p-6 mt-8">
        <h3 className="text-xl font-semibold text-gray-800 mb-4">CNN Architecture Details</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          <div className="text-center p-4 bg-gray-50 rounded-lg">
            <h4 className="font-medium text-gray-800">Convolutional Layers</h4>
            <p className="text-2xl font-bold text-blue-600">4</p>
            <p className="text-sm text-gray-600">32, 64, 128, 256 filters</p>
          </div>
          <div className="text-center p-4 bg-gray-50 rounded-lg">
            <h4 className="font-medium text-gray-800">Activation Function</h4>
            <p className="text-2xl font-bold text-green-600">ReLU</p>
            <p className="text-sm text-gray-600">Rectified Linear Unit</p>
          </div>
          <div className="text-center p-4 bg-gray-50 rounded-lg">
            <h4 className="font-medium text-gray-800">Pooling Strategy</h4>
            <p className="text-2xl font-bold text-purple-600">MaxPool</p>
            <p className="text-sm text-gray-600">2x2 + Global Average</p>
          </div>
          <div className="text-center p-4 bg-gray-50 rounded-lg">
            <h4 className="font-medium text-gray-800">Regularization</h4>
            <p className="text-2xl font-bold text-red-600">Dropout</p>
            <p className="text-sm text-gray-600">BatchNorm + 25-50%</p>
          </div>
        </div>
      </div>
    </>
  );
};

export default ModelArchitecture;