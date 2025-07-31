const express = require('express');
const multer = require('multer');
const cors = require('cors');
const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');
const path = require('path');

const app = express();
const port = process.env.PORT || 8081;
app.use(cors());
const upload = multer({ dest: 'uploads/' });

let model;

// Load model on startup
(async () => {
  model = await tf.loadLayersModel('file://model/model.json');
  console.log('✅ Model loaded');
})();

// Preprocess image buffer
const preprocessImage = async (imagePath) => {
  const imageBuffer = fs.readFileSync(imagePath);
  const decodedImage = tf.node.decodeImage(imageBuffer, 3);
  const resizedImage = tf.image.resizeBilinear(decodedImage, [224, 224]);
  const normalized = resizedImage.div(255.0);
  const batched = normalized.expandDims(0);
  return batched;
};

// Predict endpoint
app.post('/predict', upload.single('image'), async (req, res) => {
  try {
    const imagePath = req.file.path;
    const inputTensor = await preprocessImage(imagePath);
    const prediction = model.predict(inputTensor);
    const predictionData = prediction.arraySync()[0];

    const classes = ['cotton', 'denim', 'silk', 'wool'];
    const highestIndex = predictionData.indexOf(Math.max(...predictionData));
    const predictedLabel = classes[highestIndex];

    // Cleanup
    fs.unlinkSync(imagePath);

    res.json({
      prediction: predictedLabel,
      confidence: predictionData[highestIndex].toFixed(4),
    });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: 'Prediction failed' });
  }
});

// Start the server
app.listen(port, () => {
  console.log(`🚀 Fabric backend running at http://localhost:${port}`);
});

