from sklearn.feature_extraction.text import TfidfVectorizer

def create_tfidf_features(train_texts, test_texts):
    # Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=3000,   # limit vocabulary size
        stop_words='english' # remove common words
    )

    # Fit on training data and transform
    X_train = tfidf.fit_transform(train_texts)

    # Transform test data (DO NOT FIT AGAIN)
    X_test = tfidf.transform(test_texts)

    return X_train, X_test, tfidf