# 📰 Fake News Detection System

A Machine Learning and Natural Language Processing (NLP) application that classifies news articles and headlines as **REAL** or **FAKE** using a trained machine learning model.

---

## 🚀 Features

✅ Detect whether a news article is Real or Fake  
✅ Uses Natural Language Processing (TF-IDF Vectorization)  
✅ Machine Learning-based classification  
✅ Interactive Streamlit User Interface  
✅ Displays prediction confidence score  
✅ Trained on a dataset containing over 44,000 news articles

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Joblib
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Passive Aggressive Classifier

---

## 📊 Dataset

This project uses the **Fake and Real News Dataset** from Kaggle containing over **44,000 news articles**.

Dataset Source:

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

---

## 🎯 Model Accuracy

**99.42% Accuracy**

---

## 📸 Screenshots

### 🟢 Real News Prediction

![Real News Prediction](images/real.png)

---

### 🔴 Fake News Prediction

![Fake News Prediction](images/fake.png)

---

## ▶️ Run Locally

### Clone the Repository

```bash
git clone https://github.com/moneshmoni0495-tech/Fake-News-Detection.git
cd Fake-News-Detection
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Download Dataset

Download the dataset from Kaggle and place the following files inside the project folder:

- Fake.csv
- True.csv

### Train the Model

```bash
python train_model.py
```

### Run the Application

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```text
Fake-News-Detection
│
├── app.py
├── train_model.py
├── fake_news_model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
├── .gitignore
├── images
│   ├── real.png
│   └── fake.png
└── venv
```

---

## 🔮 Future Enhancements

- Support for URL-based news detection
- Display probability charts
- Detect fake news from social media posts
- Improve model using Deep Learning and Transformers
- Deploy the application online

---

## 👨‍💻 Author

**Monesh V**

