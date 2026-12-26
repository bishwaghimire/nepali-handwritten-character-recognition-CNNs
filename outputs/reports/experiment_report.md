# Nepali Handwritten Character Recognition Using CNNs

## Experimental Report

### 1. Introduction

Handwritten character recognition is a computer vision task that involves identifying characters from images of handwritten text. Differences in handwriting styles, character shapes, size, and orientation make accurate recognition challenging.

This project investigates the use of a Convolutional Neural Network (CNN) to recognize handwritten Nepali characters. The model classifies grayscale images into 58 character classes, covering Nepali digits, vowels, and consonants.

The objective is to develop a CNN-based classification model, evaluate its performance on a separate test set, and examine its classification errors.

### 2. Dataset

#### 2.1 Dataset source

The dataset was created by collecting handwritten Nepali character images from multiple online sources, including Kaggle datasets. The collected data was merged and organized into a single dataset.

The resulting dataset is publicly available on Kaggle:

**Dataset:** [Nepali Handwritten Character Dataset](https://www.kaggle.com/datasets/bishwaghimire/nepali-handwritten-character-dataset)

The dataset contains 58 character classes.

#### 2.2 Dataset distribution

The dataset is divided into training, validation, and testing subsets.

| Dataset split | Number of images | Percentage |
|---|---:|---:|
| Training | 88,550 | 69.97% |
| Validation | 18,946 | 14.97% |
| Testing | 19,052 | 15.06% |
| **Total** | **126,548** | **100%** |

The distribution is approximately 70% for training, 15% for validation, and 15% for testing.

The training set is used to update model parameters. The validation set is used to monitor performance during training and select the best checkpoint. The test set remains separate and is used for final evaluation.

The exact procedure used to divide the collected images into these subsets should be documented separately.

#### 2.3 Class distribution

The dataset contains 58 classes with different numbers of samples.

The test set contains:
- 344 images for each digit class.
- 305 images for each vowel class.
- 332 images for each consonant class.

The number of samples varies slightly between classes.

### 3. Methodology

#### 3.1 Data preprocessing

All input images are converted to grayscale and resized to 64 × 64 pixels.

The preprocessing pipeline includes:

- Grayscale conversion.
- Resizing to 64 × 64 pixels.
- Conversion to PyTorch tensors.
- Normalization using a mean of 0.5 and standard deviation of 0.5.

Data augmentation is applied only to the training set to introduce variations in the input images.

The augmentation operations include:

- Random rotation of up to 20 degrees.
- Random translation of up to 20% in both directions.
- Random shear transformation of up to 20 degrees.

Validation and test images use the same basic preprocessing without random augmentation.

#### 3.2 CNN architecture

The model consists of three convolutional blocks followed by a fully connected classifier.

| Layer | Configuration |
|---|---|
| Input | 1 × 64 × 64 grayscale image |
| Convolution block 1 | 1 → 32 → 32 channels |
| Max pooling | 2 × 2 |
| Convolution block 2 | 32 → 64 → 64 channels |
| Max pooling | 2 × 2 |
| Convolution block 3 | 64 → 128 → 128 channels |
| Max pooling | 2 × 2 |
| Flatten | 128 × 8 × 8 features |
| Fully connected | 8192 → 256 |
| Dropout | 0.5 |
| Output | 256 → 58 classes |

Each convolutional layer is followed by batch normalization and a ReLU activation function.

The classifier uses a fully connected layer, batch normalization, ReLU activation, and dropout before producing the final class scores.

#### 3.3 Training configuration

The model was trained using PyTorch with the following configuration:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input image size | 64 × 64 |
| Number of classes | 58 |
| Epochs | 20 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Cross-Entropy Loss |
| Random seed | 42 |
| Training device | CPU |

The model was trained for 20 epochs. The checkpoint with the highest validation accuracy was saved as the best model.

### 4. Training Results

The model's training and validation performance was recorded after every epoch.

#### 4.1 Training history

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 1.1295 | 68.47% | 0.1987 | 94.04% |
| 2 | 0.4444 | 86.40% | 0.1351 | 95.72% |
| 3 | 0.3334 | 89.83% | 0.1684 | 94.18% |
| 4 | 0.2717 | 91.59% | 0.0869 | 97.32% |
| 5 | 0.2365 | 92.64% | 0.0830 | 97.40% |
| 6 | 0.2129 | 93.39% | 0.0707 | 97.71% |
| 7 | 0.1971 | 94.00% | 0.0602 | 98.18% |
| 8 | 0.1818 | 94.39% | 0.0638 | 97.98% |
| 9 | 0.1717 | 94.63% | 0.1311 | 96.28% |
| 10 | 0.1617 | 94.98% | 0.0503 | 98.47% |
| 11 | 0.1573 | 95.18% | 0.0440 | 98.69% |
| 12 | 0.1439 | 95.56% | 0.0439 | 98.71% |
| 13 | 0.1379 | 95.68% | 0.0488 | 98.56% |
| 14 | 0.1339 | 95.88% | 0.0483 | 98.51% |
| 15 | 0.1298 | 96.06% | 0.0439 | 98.75% |
| **16** | **0.1274** | **96.08%** | **0.0390** | **98.92%** |
| 17 | 0.1231 | 96.27% | 0.0426 | 98.75% |
| 18 | 0.1147 | 96.45% | 0.0432 | 98.80% |
| 19 | 0.1155 | 96.39% | 0.0401 | 98.91% |
| 20 | 0.1138 | 96.50% | 0.0421 | 98.76% |

The highest validation accuracy was **98.92%**, achieved at epoch 16. The checkpoint from this epoch was selected for final evaluation.

Training loss decreased from 1.1295 in the first epoch to 0.1138 in the final epoch. Training accuracy increased from 68.47% to 96.50%.

#### 4.2 Accuracy analysis

**Figure 1. Training and validation accuracy**

![Training and validation accuracy](../figures/training_accuracy.png)

The training accuracy increases consistently throughout the experiment. The largest improvement occurs during the early epochs, after which the rate of improvement becomes smaller.

Validation accuracy starts at 94.04% and reaches 98.92% at epoch 16. It fluctuates during the early stages, particularly at epochs 3 and 9, but remains close to 98.5–98.9% during the later epochs.

The validation curve remains above the training curve throughout the experiment. One possible reason is that random augmentation makes the training samples more varied and harder to classify, while validation images are evaluated without random augmentation.

#### 4.3 Loss analysis

**Figure 2. Training and validation loss**

![Training and validation loss](../figures/training_loss.png)

Training loss decreases steadily across the 20 epochs, indicating that the model progressively reduces its training error.

Validation loss also decreases overall, although it shows some fluctuations. A noticeable increase occurs at epoch 9, where validation loss reaches 0.1311 before dropping to 0.0503 in the following epoch.

The lowest validation loss is 0.0390 at epoch 16. After this point, validation loss remains relatively stable.

Together, the accuracy and loss curves show that the model learned effectively during training and achieved its best validation accuracy at epoch 16.

### 5. Test Evaluation

The best checkpoint was evaluated using the separate test dataset containing 19,052 images.

#### 5.1 Overall performance

| Metric | Result |
|---|---:|
| Test images | 19,052 |
| Correct predictions | 18,837 |
| Incorrect predictions | 215 |
| **Test accuracy** | **98.87%** |

The model correctly classified 18,837 out of 19,052 test images, achieving an overall test accuracy of approximately 98.87%.

#### 5.2 Classification report

The classification report produced the following rounded aggregate metrics:

| Metric | Macro average | Weighted average |
|---|---:|---:|
| Precision | 0.99 | 0.99 |
| Recall | 0.99 | 0.99 |
| F1-score | 0.99 | 0.99 |

Macro averages calculate the mean across classes without weighting by the number of samples. Weighted averages account for the number of samples in each class.

The complete class-wise classification report is available in:

- `outputs/reports/classification_report.txt`
- `outputs/reports/classification_report.csv`

#### 5.3 Class-wise accuracy

The model achieved 100% accuracy on several classes, including:

- `01_1`
- `04_4`
- `08_8`
- `11_Aa`
- `15_Oo`
- `17_Ai`

The lowest class-wise accuracy was observed in the following classes:

| Class | Accuracy |
|---|---:|
| `25_gha` | 95.48% |
| `18_O` | 96.39% |
| `38_ttha` | 96.69% |
| `50_wa` | 96.69% |
| `42_pa` | 96.99% |

Although overall test accuracy is high, these results show that recognition performance varies between character classes.

Complete class-wise accuracy results are saved in `outputs/reports/character_accuracy.csv`.

### 6. Error Analysis

A total of 215 test images were incorrectly classified. The evaluation script generated a confusion matrix and additional reports to examine these errors.

#### 6.1 Frequently confused character pairs

The following table shows the most frequent directed confusion pairs:

| Actual class | Predicted class | Errors |
|---|---|---:|
| `18_O` | `19_Au` | 11 |
| `25_gha` | `40_ddha` | 9 |
| `26_kna` | `34_da` | 6 |
| `50_wa` | `44_ba` | 6 |
| `35_dha` | `39_dda` | 6 |
| `32_ta` | `08_8` | 6 |
| `45_bha` | `46_ma` | 5 |
| `14_U` | `12_I` | 5 |
| `39_dda` | `35_dha` | 4 |
| `42_pa` | `47_ya` | 4 |

The most frequent confusion occurred when the actual class was `18_O` but the model predicted `19_Au`, accounting for 11 errors.

These pairs identify classes that deserve further inspection. The confusion counts alone do not establish why the model made these mistakes. Inspecting the corresponding images may help determine whether the errors are associated with visual similarities, handwriting variation, or dataset quality.

#### 6.2 Error analysis outputs

The evaluation script generated the following files:

- `outputs/figures/confusion_matrix.png`
- `outputs/figures/character_accuracy.png`
- `outputs/reports/top_confused_pairs.csv`
- `outputs/reports/misclassified_samples.csv`
- `outputs/reports/error_frequency_by_class.csv`
- `outputs/reports/wrong_prediction_distribution.csv`

Individual confusion-pair visualizations were also generated for further inspection.

### 7. Computational Performance

The experiment was conducted on a personal laptop using CPU-based training.

| Operation | Execution time |
|---|---:|
| Model training | 4 hours, 38 minutes, 52 seconds |
| Model evaluation | 1 minute, 18 seconds |

The training process used the CPU rather than GPU acceleration. The relatively long training time reflects the computational cost of processing the dataset on the available hardware.

The evaluation process was considerably shorter than training because it involved loading the saved checkpoint and generating predictions on the test set rather than updating model parameters.

### 8. Discussion

The CNN achieved 98.92% validation accuracy and 98.87% test accuracy. The difference between these two results is small, suggesting similar performance on the validation and test sets used in this experiment.

The training curves show consistent improvement in training performance. Validation accuracy also improves and stabilizes at a high level during the later epochs.

Training accuracy remains below validation accuracy. Since training images undergo random rotation, translation, and shear augmentation while validation images do not, the training task is more varied. This may contribute to the difference. However, the dataset construction and splitting procedure should also be reviewed, particularly to check for duplicate or overlapping images across the three subsets.

The class-wise evaluation shows that the model does not perform equally across all 58 classes. Some classes reach 100% accuracy, while others have relatively more errors. The confusion analysis identifies several character pairs that account for repeated misclassifications.

The results are promising for this dataset, but they do not establish how the model will perform on handwriting collected independently from the sources used to build the dataset.

### 9. Limitations

The experiment has several limitations:

1. The dataset combines images from multiple online sources. Source-level provenance and licensing information should be documented for each source.
2. The exact procedure used to create the training, validation, and test splits needs to be recorded.
3. Duplicate or near-duplicate images across different splits have not yet been ruled out.
4. Evaluation was performed on the prepared test set. Performance on independently collected handwriting has not been established.
5. Only one CNN architecture and one primary training configuration were evaluated.
6. The experiment used CPU-based training; no GPU training comparison was performed.
7. The causes of individual classification errors have not yet been established through detailed visual inspection.

### 10. Conclusion

This project developed a CNN-based model for recognizing 58 classes of handwritten Nepali characters.

The model was trained for 20 epochs using the Adam optimizer and Cross-Entropy Loss. The best checkpoint was selected at epoch 16, achieving a validation accuracy of 98.92%.

On the separate test set, the model achieved **98.87% accuracy**, correctly classifying 18,837 out of 19,052 images.

The class-wise evaluation and confusion analysis identified several character classes and pairs where prediction errors occurred. These findings provide a basis for further investigation and improvements to the model.

### 11. Future Work

Possible directions for future work include:

- Inspecting frequently confused character pairs and their misclassified images.
- Checking for duplicate or overlapping images across dataset splits.
- Comparing the current CNN with alternative architectures.
- Evaluating different data augmentation strategies.
- Testing the model on independently collected handwritten samples.
- Exploring model compression and quantization to reduce model size and inference cost.
- Measuring inference speed and memory usage on different hardware.

### 12. Reproducibility

The project uses PyTorch and a fixed random seed of 42.

Training and evaluation can be run from the project root:

```bash
python code/train.py
python code/evaluate.py
```

The best model checkpoint is saved at:

```text
outputs/models/best_model.pth
```

Training logs, evaluation reports, and generated figures are stored under:

```text
outputs/
├── figures/
├── logs/
├── models/
└── reports/
```

The dataset is available at:

https://www.kaggle.com/datasets/bishwaghimire/nepali-handwritten-character-dataset

For reproducibility, the project should also retain its dependency versions, dataset preparation procedure, and exact split-generation method.