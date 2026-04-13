Mixed Signals Classifier 🤖💬

Predicting relationship intent using behavioral data + machine learning

Ever struggled to decode mixed signals?
Hot-cold texting, vague plans, serious vibes but no labels…

Instead of overthinking, I framed it as a multi-class classification problem and built a model that predicts relationship intent from behavioral patterns.

Turns out… confusion is just unstructured data.

🚀 Overview

This project uses machine learning to classify relationship intent based on conversational and behavioral signals.

The model predicts probabilities for:

Casual
Situationship
Serious
Friendship
Physical
Not Interested

Example prediction:

Casual — 89%
Situationship — 5.9%
Friendship — 2.6%
Serious — 1.7%                                                                                <img width="1315" height="902" alt="image" src="https://github.com/user-attachments/assets/d3d10f6c-8f1f-45d4-b0c8-18ad31029216" />


🧠 Features Used

Behavioral signals converted into structured inputs:

Conversation initiation ratio
Response time consistency
Hot–cold communication patterns
Planning effort score
Emotional depth score
Late-night texting frequency
Future talk frequency
Label avoidance indicators
Message length variability
Follow-through rate


📊 Dataset
1000 behavioral samples
Multi-class labeled dataset
Imbalanced classes handled with SMOTE
Feature scaling applied
Label encoding for targets
Classes: 6
Samples: 1000
Task: Multi-class classification                      <img width="1248" height="632" alt="post2" src="https://github.com/user-attachments/assets/0d82c22d-c309-415e-9ec2-71cb5c34f9e3" />





🏗 Model Architecture

This project uses a weighted ensemble of:

1. Deep Neural Network
Dense layers
ReLU activation
Dropout regularization
Softmax output
2. Random Forest
Non-linear pattern detection
Robust to noise
Feature importance extraction
3. XGBoost
Gradient boosting
Handles feature interactions
High performance on tabular data
Final Prediction

Weighted soft voting ensemble:

Final = w1 * DNN + w2 * RF + w3 * XGBoost

Weights optimized for best validation accuracy.


📈 Performance
Metric	Score
Accuracy	94.67%
Weighted F1	0.94
Precision	0.94
Recall	0.94

Ensemble outperformed all individual models.                                                <img width="1246" height="755" alt="post1" src="https://github.com/user-attachments/assets/113e884c-5679-4962-883d-5b2a47cae179" />


⚙️ Tech Stack
Python
TensorFlow / Keras
scikit-learn
XGBoost
NumPy
Pandas
Matplotlib
Seaborn
imbalanced-learn (SMOTE)
Joblib
ipywidgets


📁 Project Structure
mixed-signals-classifier/
│
├── data/
│   └── dataset.csv
│
├── models/
│   ├── dnn_model.h5
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── ensemble.pkl
│
├── notebooks/
│   └── training.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── ensemble.py
│
├── requirements.txt
└── README.md


💡 Motivation

Mixed signals are hard to interpret because:

behavior is inconsistent
signals are subjective
emotions bias judgment

Machine learning helps by:

structuring behavior
removing emotional bias
predicting probabilistic intent

