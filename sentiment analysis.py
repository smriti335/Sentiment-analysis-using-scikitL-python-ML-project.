from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

#training data
texts=[
    "I love this product",
    " I love the quality of this product",
    "This is an amazing exprience",
    "I am very happy with the product",
    "Worth buying",
    "Better than i expected",
    "I am very happy with the service",
    "satisfiyed",
    "I hate this product",
    "Worst perchase",
    "I am very disappointed with the product",
    "Very bad item",
    "Disappointed with the service",
    "Not worth it",
    "Fake product",
    "duplicate product",
    "Horrible experience",
    "Bad quality"
    ]

labels = [
    "Positive",
    "Positive",
    "positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative"
    ]

#convert text to number 
vectorizer = CountVectorizer()
X= vectorizer.fit_transform(texts)


#train the model

model = MultinomialNB()
model.fit(X , labels)

print("Model trained succsfully!")
print("Type 'exit' to stop.\n" )

while True:
   user_text = input ("Enter a sentance: ")

   if user_text.lower() == "exit":
      print("Programe ended.")
      break


#convert user input into numbers
user_vector = vectorizer.transform([user_text])

#predict sentiment 

prediction = model.predict(user_vector)
print("Sentiment:", prediction[0])
print()





