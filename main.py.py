import pandas as pd
import string
import nltk
import flet as ft

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from nltk.corpus import stopwords

nltk.download('stopwords')

# Load dataset
data = pd.read_csv('spam.csv', encoding='latin-1')
data = data.rename(columns={'v1': 'label', 'v2': 'text'})
data = data[['label', 'text']]

# Preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [word for word in text.split() if word not in stopwords.words('english')]
    return ' '.join(words)

data['text'] = data['text'].apply(preprocess)
data['label_enc'] = data['label'].map({'ham': 0, 'spam': 1})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label_enc'], test_size=0.2, random_state=42)

# Vectorize & Train
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predict function
def predict_spam(message):
    msg = preprocess(message)
    vec = vectorizer.transform([msg])
    pred = model.predict(vec)
    return "🚨 Spam" if pred[0] == 1 else "✅ Ham"

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test_vec))
report = classification_report(y_test, model.predict(X_test_vec))

# Flet App
def main(page: ft.Page):
    page.title = "📱 SMS Spam Detector"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.scroll = ft.ScrollMode.AUTO
    page.padding = 20

    result_text = ft.Text("", size=16, color=ft.Colors.WHITE)
    accuracy_text = ft.Text("", size=14, color=ft.Colors.GREEN_900)
    report_text = ft.Text("", size=12, selectable=True)

    input_field = ft.TextField(
        label="✉️ Type your SMS message here...",
        multiline=True,
        min_lines=3,
        max_lines=4,
        width=500,
        border_radius=10,
        filled=True
    )

    def on_submit(e):
        user_input = input_field.value
        if user_input:
            user_input = user_input.strip()
            prediction = predict_spam(user_input)
            result_text.value = f"Prediction: {prediction}"
        else:
            result_text.value = "⚠️ Please enter a message."
        page.update()

    def on_accuracy(e):
        accuracy_text.value = f"✅ Accuracy: {accuracy * 100:.2f}%"
        page.update()

    def on_metrics(e):
        report_text.value = f"{report}"
        page.update()

    def on_clear(e):
        input_field.value = ""
        result_text.value = ""
        accuracy_text.value = ""
        report_text.value = ""
        page.update()

    # Buttons
    btn_predict = ft.ElevatedButton("🔍 Predict", on_click=on_submit)
    btn_accuracy = ft.OutlinedButton("📈 Accuracy", on_click=on_accuracy)
    btn_metrics = ft.OutlinedButton("📊 Evaluation", on_click=on_metrics)
    btn_clear = ft.TextButton("🧹 Clear", on_click=on_clear)

    # Layout
    page.add(
        ft.Column(
            [
                ft.Text("📨 SMS Spam Classifier", size=24, weight=ft.FontWeight.BOLD),
                ft.Text("Built with Python, Scikit-learn, and Flet", size=14, italic=True, color=ft.Colors.GREY),
                ft.Divider(height=20),
                input_field,
                ft.Container(
                    content=result_text,
                    bgcolor=ft.Colors.BLUE_400,
                    border_radius=10,
                    padding=10,
                    alignment=ft.alignment.center
                ),
                ft.Divider(height=10),
                ft.Row([btn_predict, 
                        btn_accuracy, 
                        btn_metrics, 
                        btn_clear], spacing=10),
                accuracy_text,
                ft.Divider(height=10),
                report_text,
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=20
        )
    )

ft.app(target=main)
