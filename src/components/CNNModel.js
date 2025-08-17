import * as tf from '@tensorflow/tfjs';
import { modelConfig } from '../utils/modelConfig';

export class CNNNationalityModel {
  constructor() {
    this.model = null;
    this.isLoaded = false;
  }

  async initialize() {
    try {
      // Create the main CNN backbone
      const input = tf.input({ shape: modelConfig.inputShape });
      
      // First Convolutional Block
      let x = tf.layers.conv2d({
        filters: modelConfig.architecture.conv1.filters,
        kernelSize: modelConfig.architecture.conv1.kernelSize,
        activation: 'relu',
        padding: 'same'
      }).apply(input);
      
      x = tf.layers.batchNormalization().apply(x);
      x = tf.layers.maxPooling2d({ poolSize: 2 }).apply(x);
      x = tf.layers.dropout({ rate: modelConfig.architecture.dropout.rate }).apply(x);

      // Second Convolutional Block
      x = tf.layers.conv2d({
        filters: modelConfig.architecture.conv2.filters,
        kernelSize: modelConfig.architecture.conv2.kernelSize,
        activation: 'relu',
        padding: 'same'
      }).apply(x);
      
      x = tf.layers.batchNormalization().apply(x);
      x = tf.layers.maxPooling2d({ poolSize: 2 }).apply(x);
      x = tf.layers.dropout({ rate: modelConfig.architecture.dropout.rate }).apply(x);

      // Third Convolutional Block
      x = tf.layers.conv2d({
        filters: modelConfig.architecture.conv3.filters,
        kernelSize: modelConfig.architecture.conv3.kernelSize,
        activation: 'relu',
        padding: 'same'
      }).apply(x);
      
      x = tf.layers.batchNormalization().apply(x);
      x = tf.layers.maxPooling2d({ poolSize: 2 }).apply(x);
      x = tf.layers.dropout({ rate: modelConfig.architecture.dropout.rate }).apply(x);

      // Fourth Convolutional Block
      x = tf.layers.conv2d({
        filters: modelConfig.architecture.conv4.filters,
        kernelSize: modelConfig.architecture.conv4.kernelSize,
        activation: 'relu',
        padding: 'same'
      }).apply(x);
      
      x = tf.layers.batchNormalization().apply(x);
      x = tf.layers.maxPooling2d({ poolSize: 2 }).apply(x);
      x = tf.layers.dropout({ rate: modelConfig.architecture.dropout.rate }).apply(x);

      // Global Average Pooling
      x = tf.layers.globalAveragePooling2d().apply(x);

      // Dense layers
      x = tf.layers.dense({
        units: modelConfig.architecture.dense1.units,
        activation: 'relu'
      }).apply(x);
      x = tf.layers.dropout({ rate: modelConfig.architecture.dropout.denseRate }).apply(x);

      const features = tf.layers.dense({
        units: modelConfig.architecture.dense2.units,
        activation: 'relu'
      }).apply(x);

      // Multi-task outputs
      const nationalityOutput = tf.layers.dense({
        units: modelConfig.nationalities.length,
        activation: 'softmax',
        name: 'nationality'
      }).apply(features);

      const emotionOutput = tf.layers.dense({
        units: modelConfig.emotions.length,
        activation: 'softmax',
        name: 'emotion'
      }).apply(features);

      const ageOutput = tf.layers.dense({
        units: modelConfig.ageRanges.length,
        activation: 'softmax',
        name: 'age'
      }).apply(features);

      const colorOutput = tf.layers.dense({
        units: modelConfig.colors.length,
        activation: 'softmax',
        name: 'color'
      }).apply(features);

      // Create the model
      this.model = tf.model({
        inputs: input,
        outputs: [nationalityOutput, emotionOutput, ageOutput, colorOutput]
      });

      // Compile the model
      this.model.compile({
        optimizer: tf.train.adam(0.001),
        loss: {
          nationality: 'categoricalCrossentropy',
          emotion: 'categoricalCrossentropy',
          age: 'categoricalCrossentropy',
          color: 'categoricalCrossentropy'
        },
        metrics: ['accuracy']
      });

      this.isLoaded = true;
      return true;
    } catch (error) {
      console.error('Error initializing CNN model:', error);
      return false;
    }
  }

  async predict(preprocessedImage) {
    if (!this.isLoaded || !this.model) {
      throw new Error('Model not loaded');
    }

    try {
      const predictions = this.model.predict(preprocessedImage);
      
      // Get prediction arrays
      const nationalityPred = await predictions[0].data();
      const emotionPred = await predictions[1].data();
      const agePred = await predictions[2].data();
      const colorPred = await predictions[3].data();

      // Find max indices
      const nationalityIdx = nationalityPred.indexOf(Math.max(...nationalityPred));
      const emotionIdx = emotionPred.indexOf(Math.max(...emotionPred));
      const ageIdx = agePred.indexOf(Math.max(...agePred));
      const colorIdx = colorPred.indexOf(Math.max(...colorPred));

      // Clean up tensors
      predictions.forEach(tensor => tensor.dispose());

      return {
        nationality: {
          label: modelConfig.nationalities[nationalityIdx],
          confidence: Math.max(...nationalityPred)
        },
        emotion: {
          label: modelConfig.emotions[emotionIdx],
          confidence: Math.max(...emotionPred)
        },
        age: {
          label: modelConfig.ageRanges[ageIdx],
          confidence: Math.max(...agePred)
        },
        color: {
          label: modelConfig.colors[colorIdx],
          confidence: Math.max(...colorPred)
        }
      };
    } catch (error) {
      console.error('Error during prediction:', error);
      throw error;
    }
  }

  getModelSummary() {
    if (!this.model) return null;
    
    return {
      totalParams: this.model.countParams(),
      layers: this.model.layers.length,
      inputShape: modelConfig.inputShape,
      outputTasks: 4
    };
  }
}