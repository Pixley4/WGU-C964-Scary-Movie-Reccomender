import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('Horror Movies IMDb.csv')
df['Votes'] = df['Votes'].str.replace(',', '').astype(int)
df = df.dropna(subset=['Rating', 'Votes', 'Movie Year'])

genre_mapping = {'Horror': 10, 'Sci-Fi': 9, 'Mystery': 8, 'Thriller': 7,'Drama': 6, 'Fantasy': 5, 'Action': 5, 'Comedy': 1}

def avg_scare_score(genres):
    genre_list = genres.split(',')
    scores = [genre_mapping.get(g.strip(), 0) for g in genre_list]
    return sum(scores) / len(scores) if scores else 0

df['scarelvl'] = df['Genre'].apply(avg_scare_score)

X = df[['Rating', 'Votes', 'Movie Year']]
df['scarelvl'] = df['scarelvl'].round().astype(int)
y = df['scarelvl']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Normalize features for better KNN performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)


#sns.jointplot(x='scarelvl', y='Movie Year', data=df, kind='scatter')
#sns.pairplot(df, kind='scatter', plot_kws={'alpha': 0.4})

def recommend_knn(scare_input):
    scare_input = int(scare_input)
    df['Predicted_Scarelvl'] = knn.predict(scaler.transform(df[['Rating', 'Votes', 'Movie Year']]))

    filtered = df[df['Predicted_Scarelvl'] == scare_input].sort_values(by='Rating', ascending=False)
    return filtered.iloc[0]['Movie Title'] if not filtered.empty else "No movie found."

try:
    desired = int(input("How scary do you want your movie to be? (1–10): "))
    if 1 <= desired <= 10:
        print(recommend_knn(desired))
    else:
        raise ValueError
except ValueError:
    print("❌ Please enter a valid number between 1 and 10.")
