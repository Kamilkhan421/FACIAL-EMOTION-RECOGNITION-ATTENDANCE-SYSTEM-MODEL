import React from 'react';
import { User, Heart, Calendar, Palette, Brain, RefreshCw } from 'lucide-react';

const ResultCard = ({ icon, label, value, color = "blue", confidence = null }) => (
  <div className={`bg-white rounded-lg p-4 shadow-md border-l-4 border-${color}-500`}>
    <div className="flex items-center space-x-3">
      <div className={`p-2 bg-${color}-100 rounded-lg`}>
        {icon}
      </div>
      <div className="flex-1">
        <p className="text-sm font-medium text-gray-600">{label}</p>
        <p className={`text-lg font-bold text-${color}-600`}>{value}</p>
        {confidence && (
          <p className="text-xs text-gray-500">
            Confidence: {(confidence * 100).toFixed(1)}%
          </p>
        )}
      </div>
    </div>
  </div>
);

const ProcessingSteps = ({ steps, isProcessing }) => (
  <div className="bg-gray-50 rounded-lg p-4 mb-4">
    <h4 className="font-medium text-gray-800 mb-2">CNN Processing Steps:</h4>
    <div className="space-y-1">
      {steps.map((step, index) => (
        <div key={index} className="flex items-center text-sm">
          <div className="w-2 h-2 bg-green-500 rounded-full mr-2"></div>
          <span className="text-gray-600">{step}</span>
        </div>
      ))}
      {isProcessing && steps.length < 10 && (
        <div className="flex items-center text-sm">
          <RefreshCw className="w-2 h-2 animate-spin text-blue-500 mr-2" />
          <span className="text-blue-600">Processing...</span>
        </div>
      )}
    </div>
  </div>
);

const ResultsDisplay = ({ results, isProcessing, processingSteps }) => {
  if (!results && !isProcessing) {
    return (
      <div className="bg-white rounded-xl shadow-lg p-6">
        <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center">
          <User className="mr-2" />
          CNN Analysis Results
        </h2>
        <div className="text-center py-12">
          <Brain className="mx-auto h-16 w-16 text-gray-300 mb-4" />
          <p className="text-gray-500">Upload and analyze an image to see CNN predictions</p>
        </div>
      </div>
    );
  }

  if (isProcessing) {
    return (
      <div className="bg-white rounded-xl shadow-lg p-6">
        <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center">
          <User className="mr-2" />
          CNN Analysis Results
        </h2>
        <ProcessingSteps steps={processingSteps} isProcessing={isProcessing} />
        <div className="text-center py-8">
          <div className="relative">
            <RefreshCw className="animate-spin mx-auto h-12 w-12 text-blue-500 mb-4" />
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="w-8 h-8 bg-blue-100 rounded-full"></div>
            </div>
          </div>
          <p className="text-gray-600 font-medium">Running CNN Analysis...</p>
          <p className="text-sm text-gray-500 mt-2">
            Processing through {processingSteps.length}/10 layers
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white rounded-xl shadow-lg p-6">
      <h2 className="text-2xl font-semibold text-gray-800 mb-4 flex items-center">
        <User className="mr-2" />
        CNN Analysis Results
      </h2>
      
      <div className="space-y-4">
        {/* Model Performance Info */}
        <div className="bg-gray-50 rounded-lg p-4 mb-4">
          <div className="grid grid-cols-3 gap-4 text-sm">
            <div className="text-center">
              <p className="font-medium text-gray-800">
                {(results.nationality.confidence * 100).toFixed(1)}%
              </p>
              <p className="text-gray-600">Confidence</p>
            </div>
            <div className="text-center">
              <p className="font-medium text-gray-800">{results.processingTime}</p>
              <p className="text-gray-600">Process Time</p>
            </div>
            <div className="text-center">
              <p className="font-medium text-gray-800">{results.totalParameters}</p>
              <p className="text-gray-600">Parameters</p>
            </div>
          </div>
        </div>

        {/* Primary Predictions */}
        <ResultCard
          icon={<User className="h-5 w-5 text-blue-600" />}
          label="Predicted Nationality"
          value={results.nationality.label}
          color="blue"
          confidence={results.nationality.confidence}
        />

        <ResultCard
          icon={<Heart className="h-5 w-5 text-pink-600" />}
          label="Detected Emotion"
          value={results.emotion.label}
          color="pink"
          confidence={results.emotion.confidence}
        />

        {/* Conditional Predictions */}
        {results.age && (
          <ResultCard
            icon={<Calendar className="h-5 w-5 text-green-600" />}
            label="Age Range"
            value={results.age.label}
            color="green"
            confidence={results.age.confidence}
          />
        )}

        {results.color && (
          <ResultCard
            icon={<Palette className="h-5 w-5 text-purple-600" />}
            label="Dress Color"
            value={results.color.label}
            color="purple"
            confidence={results.color.confidence}
          />
        )}

        {/* Prediction Logic Info */}
        <div className="bg-blue-50 rounded-lg p-4 mt-4">
          <h4 className="font-medium text-blue-800 mb-2">Prediction Logic:</h4>
          <div className="text-sm text-blue-700 space-y-1">
            {results.nationality.label === 'Indian' && (
              <p>• Indian nationality → Age + Dress Color + Emotion prediction</p>
            )}
            {results.nationality.label === 'United States' && (
              <p>• US nationality → Age + Emotion prediction</p>
            )}
            {results.nationality.label === 'African' && (
              <p>• African nationality → Dress Color + Emotion prediction</p>
            )}
            {!['Indian', 'United States', 'African'].includes(results.nationality.label) && (
              <p>• Other nationality → Nationality + Emotion prediction only</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultsDisplay;