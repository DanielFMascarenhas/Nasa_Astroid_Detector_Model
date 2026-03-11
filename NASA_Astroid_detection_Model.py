import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV


df = pd.read_csv("nasa.csv")
# print(df.head())
# print(df.describe())

df.drop(columns=['Neo Reference ID','Est Dia in M(min)','Est Dia in M(max)','Est Dia in Miles(min)','Est Dia in Miles(max)','Est Dia in Feet(min)','Est Dia in Feet(max)','Relative Velocity km per hr','Miss Dist.(lunar)','Miss Dist.(kilometers)','Miss Dist.(miles)','Orbiting Body','Equinox','Close Approach Date','Orbit Determination Date'], inplace=True)
# print(df.head())
# print(df.describe())

# Removing outlier
df.drop(df[df['Est Dia in KM(min)'] > 10].index, inplace=True)
# print(df.head())
# print(df.describe())




df_Y = df['Hazardous'].astype(int)
print(df_Y.head())

df_X = df.drop(columns=['Hazardous'])

X_train, X_test, Y_train, Y_test = train_test_split(df_X,df_Y,test_size=0.2,random_state=42)


# print("5 best values of RandomForestClassifier: ",cross_val_score(RandomForestClassifier(),X_train,Y_train))
# print("5 best values of GaussianNB: ",cross_val_score(GaussianNB(),X_train,Y_train))
# print("5 best values of SVM: ",cross_val_score(SVC(),X_train,Y_train))
# print("5 best values of KNN: ",cross_val_score(KNeighborsClassifier(),X_train,Y_train))

#With output above, RandonForestClassifier is the best fit model

model = RandomForestClassifier(n_estimators=200,criterion='entropy',random_state=42)
model.fit(X_train,Y_train)
# y_pred = model.predict(X_test)
# model.fit(X_train,Y_train)
print("Final score: ",model.score(X_test,Y_test))

# model_params =  {
#     'random_forest': {
#         'model': RandomForestClassifier(),
#         'params' : {
#             'n_estimators': [50,100,200],
#             'criterion': ['gini','entropy'],
#             'random_state': [30,42,50],
#         }
#     }
#     }
#
#
# scores = []
#
# for model_name, mp in model_params.items():
#     clf = GridSearchCV(mp['model'], mp['params'], cv=5, return_train_score=False)
#     clf.fit(df_X, df_Y)
#     scores.append({
#         'model': model_name,
#         'best_score': clf.best_score_,
#         'best_params': clf.best_params_
#     })
#
# df = pd.DataFrame(scores, columns=['model', 'best_score', 'best_params'])
#
# print(df)


# Pre-processing of data
# Check for outliers if any?
# Define x, Y. Split it.
# Tentatively decide which models to choose - Random Forest, Gaussian Naive Bayes, SVM. KNN
# Use K fold model evaluation technique
# Accordingly use GridSearchCV for further fine-tuning
# Perform PCA for features reduction. & repeat above process again to get better accuracy.




