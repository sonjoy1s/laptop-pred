import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder,OrdinalEncoder,OneHotEncoder,RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression,Ridge
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,AdaBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import VotingRegressor,StackingRegressor
from sklearn.linear_model import Lasso , Ridge


from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error,classification_report

import warnings
warnings.filterwarnings("ignore")
import warnings
warnings.filterwarnings('ignore')
# Data Loading
df = pd.read_csv("data.csv")
print(df.head())

df.drop(columns=['Unnamed: 0.1','Unnamed: 0'],inplace=True)
df['price_log'] = np.log1p(df['price'])
df.drop(columns=['price'],inplace=True)
X = df.drop('price_log',axis=1)
y = df['price_log']

numerical_features = X.select_dtypes(include=['int64','float64']).columns
print(numerical_features)
categorical_features = X.select_dtypes(include=['object']).columns
print(categorical_features)


num_transformer = Pipeline (
    steps = [
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ]
)


cat_transformer = Pipeline( steps = [
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
] )


#combine them
preprocessor = ColumnTransformer(
    transformers= [
        ('num',num_transformer,numerical_features),
        ('cat',cat_transformer,categorical_features)
    ]
    )



#base learner

reg_lr = LinearRegression()
reg_ridge = Ridge( alpha=10 )
reg_lasso = Lasso( alpha=0.01 )
reg_rf = RandomForestRegressor( n_estimators=200, random_state=42 )
reg_gb = GradientBoostingRegressor( n_estimators=200 , random_state=42 )
reg_xgb = XGBRegressor( n_estimators=100 ,learning_rate=0.5 ,random_state=42 )
reg_lgb = LGBMRegressor( n_estimators=100 , random_state=42 )
reg_ada = AdaBoostRegressor( n_estimators=100 , random_state=42 )


X_train,X_test, y_train, y_test = train_test_split(X,y, test_size = 0.25 , random_state=42)


#stacking
stacking_reg = StackingRegressor(
    estimators=[
        ('lr',reg_lr),
        ('rf',reg_rf),
        ('gb',reg_gb),
        ('xgb',reg_xgb),
        ('ridge',reg_ridge)
])


pipe = Pipeline(
    steps = [
        ('preprocessor',preprocessor),
        ('regressor',stacking_reg)
    ]
)



pipe.fit(X_train,y_train)
y_pred = pipe.predict(X_test)
R2 = r2_score(y_test,y_pred)
print(f'R2 Score: {R2}')




import pickle
filename = 'skrg.pkl'
with open(filename,"wb") as file:
  pickle.dump(stacking_reg,file)