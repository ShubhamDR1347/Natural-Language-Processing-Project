# SMS Spam Classification using NLP and Machine Learning

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify SMS messages as either **Spam** or **Ham (Legitimate)**.

The objective was to build a model that can identify unwanted promotional and fraudulent messages while correctly recognising normal conversations.

## Dataset

- **Dataset:** SMS Spam Collection
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Total messages:** 5,572
- **Ham messages:** 4,825
- **Spam messages:** 747

## Technologies Used

- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data loading and exploratory data analysis.
2. Text preprocessing:
   - Lowercasing
   - Punctuation removal
   - Tokenisation
   - Stop-word removal
   - Lemmatization
3. Text representation using TF-IDF.
4. Stratified train-test split (80:20).
5. Model training using Multinomial Naive Bayes.
6. Model evaluation using classification metrics.
7. Confusion matrix and error analysis.
8. Saving the trained model and vectorizer.
9. Testing predictions on new SMS messages.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 97.04% |
| Spam Precision | 100% |
| Spam Recall | 77.85% |
| Spam F1-score | 87.55% |

The model achieved 97.04% accuracy on the held-out test dataset.

It achieved perfect spam precision on this test set, although its spam recall indicates that some spam messages were still missed.

## Model Architecture

This project uses a traditional Machine Learning approach:

**SMS Message → Text Preprocessing → TF-IDF Vectorisation → Multinomial Naive Bayes → Spam/Ham Prediction**

## Saved Model

The trained model and TF-IDF vectorizer are saved using Joblib:

- `spam_classifier.pkl`
- `tfidf_vectorizer.pkl`

## Key Learning Outcomes

Through this project, I gained practical experience with:

- NLP text preprocessing techniques.
- Converting text into numerical representations.
- TF-IDF and its role in text classification.
- Handling imbalanced datasets.
- Training and evaluating a classification model.
- Understanding precision, recall, F1-score and confusion matrices.
- Performing error analysis.
- Saving and reusing trained ML models.

## Future Improvements

- Experiment with different classification algorithms.
- Improve spam recall while maintaining high precision.
- Explore word embeddings and deep learning approaches.
- Build an interactive application using Streamlit.

## Conclusion

This project provided practical experience in applying NLP techniques to a real-world text classification problem. It also helped me understand the complete workflow of building, evaluating and deploying a basic machine learning model.
