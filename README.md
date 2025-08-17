# Image Captioning using RNN

This markdown file documents the process of building an image caption generator using a Recurrent Neural Network (RNN) architecture. The approach can be extended to use LSTM (Long Short-Term Memory) or GRU (Gated Recurrent Unit) layers for improved performance and handling of longer dependencies.

---

## Overview
This notebook demonstrates how to generate captions for images using features extracted from images and a simple RNN-based sequence model. The workflow includes data preprocessing, feature extraction, model building, training, and evaluation.

---

## Table of Contents
- [Image Captioning using RNN](#image-captioning-using-rnn)
  - [Overview](#overview)
  - [Table of Contents](#table-of-contents)
  - [Importing Libraries](#importing-libraries)
  - [Dataset and Features](#dataset-and-features)
  - [Preprocessing Captions](#preprocessing-captions)
  - [Tokenization](#tokenization)
  - [Data Splitting](#data-splitting)
  - [Data Generator](#data-generator)
  - [RNN Model Architecture](#rnn-model-architecture)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Extending to LSTM](#extending-to-lstm)
  - [References](#references)

---

## Importing Libraries
Essential libraries such as TensorFlow/Keras, NumPy, Matplotlib, and others are imported for data handling, model building, and evaluation.

## Dataset and Features
- Image features are extracted using a pre-trained CNN (e.g., VGG16) and saved as pickle files.
- Captions are loaded and mapped to image IDs.

## Preprocessing Captions
- Captions are cleaned (lowercased, punctuation removed, start/end tokens added).
- Each image is associated with multiple captions.

## Tokenization
- Captions are tokenized using Keras' `Tokenizer`.
- Vocabulary size and maximum caption length are determined.

## Data Splitting
- The dataset is split into training and testing sets.

## Data Generator
- A generator function yields batches of image features and tokenized caption sequences for model training.

## RNN Model Architecture
- The model consists of an embedding layer, a simple RNN (can be replaced with LSTM/GRU), and dense layers to predict the next word in the sequence.
- Image features and caption sequences are combined as input.

```python
# Example RNN-based model (replace SimpleRNN with LSTM for extension)
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, Dense, Dropout, concatenate
from tensorflow.keras.models import Model

# Image feature input
image_input = Input(shape=(feature_dim,))
img_dense = Dense(256, activation='relu')(image_input)

# Caption input
caption_input = Input(shape=(max_caption_length,))
caption_embed = Embedding(vocab_size, 256, mask_zero=True)(caption_input)
caption_rnn = SimpleRNN(256)(caption_embed)

# Combine features
decoder = concatenate([img_dense, caption_rnn])
decoder_dense = Dense(256, activation='relu')(decoder)
output = Dense(vocab_size, activation='softmax')(decoder_dense)

model = Model(inputs=[image_input, caption_input], outputs=output)
model.compile(loss='categorical_crossentropy', optimizer='adam')
```

## Training
- The model is trained using the data generator for a specified number of epochs.

## Evaluation
- Model performance is evaluated using BLEU scores.
- Functions are provided to generate captions for new images and compare them to actual captions.

## Extending to LSTM
This RNN-based approach can be easily extended to use LSTM or GRU layers for better handling of long-term dependencies in captions. Simply replace `SimpleRNN` with `LSTM` or `GRU` in the model architecture.

---

## References
- [Keras Documentation](https://keras.io/)
- [BLEU Score](https://en.wikipedia.org/wiki/BLEU)
- [VGG16 Paper](https://arxiv.org/abs/1409.1556)
