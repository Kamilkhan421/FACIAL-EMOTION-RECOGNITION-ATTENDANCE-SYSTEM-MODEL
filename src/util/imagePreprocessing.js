import * as tf from '@tensorflow/tfjs';

export const preprocessImage = (imageElement) => {
  return tf.tidy(() => {
    // Convert image to tensor
    const tensor = tf.browser.fromPixels(imageElement);
    
    // Resize to model input size (224x224)
    const resized = tf.image.resizeBilinear(tensor, [224, 224]);
    
    // Normalize pixel values to [0, 1]
    const normalized = resized.div(255.0);
    
    // Add batch dimension
    const batched = normalized.expandDims(0);
    
    return batched;
  });
};

export const createImageElement = (imageSrc) => {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = imageSrc;
  });
};

export const validateImageFile = (file) => {
  const validTypes = ['image/jpeg', 'image/png', 'image/jpg', 'image/webp'];
  const maxSize = 10 * 1024 * 1024; // 10MB
  
  if (!validTypes.includes(file.type)) {
    throw new Error('Invalid file type. Please upload JPEG, PNG, or WebP images.');
  }
  
  if (file.size > maxSize) {
    throw new Error('File too large. Please upload images smaller than 10MB.');
  }
  
  return true;
};