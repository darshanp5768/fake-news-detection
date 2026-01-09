import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, accuracy_score, classification_report

# === Expanded Static Dataset ===
real_texts = [
    "The government passed a new healthcare law today.",
    "Scientists discover new planet in solar system.",
    "The local football team won their championship game.",
    "New study shows benefits of regular exercise.",
    "Tech company launches latest smartphone model.",
    "Economy grows steadily over last quarter.",
    "Scientists develop a vaccine for new virus.",
    "City council approves new public park.",
    "New software update improves phone performance.",
    "Electric cars sales increase worldwide.",
] * 10  # 10 times to get 100 real texts

fake_texts = [
    "Alien spaceship lands in downtown city.",
    "Celebrity endorses miracle weight loss cure.",
    "Deepfake video shows politician in scandal.",
    "Fake news claims vaccine causes disease.",
    "Man claims he time traveled to the future.",
    "Hoax article says earth will end tomorrow.",
    "False report about secret government experiments.",
    "Conspiracy theory links 5G to health problems.",
    "Photoshop image shows celebrity in crime scene.",
    "Fake audio recording of CEO leaked online.",
] * 10  # 10 times to get 100 fake texts

texts = real_texts + fake_texts
labels = [0]*100 + [1]*100  # 0=Real, 1=Fake

# === Vectorize texts ===
vectorizer = TfidfVectorizer(stop_words='english', max_features=200)
X = vectorizer.fit_transform(texts)
y = np.array(labels)

# === Split into train/test sets ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

# === Train logistic regression ===
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# === Evaluate model ===
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"\nModel accuracy on test set: {accuracy_score(y_test, y_pred):.2f}")
print("Classification Report:\n", classification_report(y_test, y_pred))

# === User input ===
user_text = input("\nEnter a text to check if it is REAL or FAKE:\n")

user_vec = vectorizer.transform([user_text])
user_pred = model.predict(user_vec)[0]
user_prob = model.predict_proba(user_vec)[0][1]

if user_pred == 0:
    print("\nPrediction: REAL text")
else:
    print("\nPrediction: FAKE text")

print(f"Confidence score for FAKE: {user_prob:.2f}")

# === Plot ROC curve ===
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0, 1])
plt.ylim([0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Deepfake Text Detection')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()