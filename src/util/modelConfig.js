export const modelConfig = {
  inputShape: [224, 224, 3],
  nationalities: [
    'Indian', 'United States', 'African', 'Chinese', 
    'European', 'Middle Eastern', 'Latino'
  ],
  emotions: [
    'Happy', 'Sad', 'Angry', 'Surprised', 
    'Neutral', 'Fear', 'Disgust'
  ],
  ageRanges: [
    '18-25', '26-35', '36-45', '46-55', '56-65', '65+'
  ],
  colors: [
    'Black', 'White', 'Blue', 'Red', 'Green', 
    'Yellow', 'Purple', 'Orange', 'Pink', 'Brown'
  ],
  
  // CNN Architecture parameters
  architecture: {
    conv1: { filters: 32, kernelSize: 3 },
    conv2: { filters: 64, kernelSize: 3 },
    conv3: { filters: 128, kernelSize: 3 },
    conv4: { filters: 256, kernelSize: 3 },
    dense1: { units: 512 },
    dense2: { units: 256 },
    dropout: { rate: 0.25, denseRate: 0.5 }
  }
};

export default modelConfig;