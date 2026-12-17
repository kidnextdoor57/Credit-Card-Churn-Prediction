from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def create_preprocessing(x):
    categorical_cols = x.select_dtypes(include = ['object']).columns
    enc_card = ['Blue', 'Silver', 'Gold', 'Platinum']
    enc = ['Card_Category']
    categorical_cols = [c for c in categorical_cols if c not in enc]
    numerical_cols = x.select_dtypes(include = ['int', 'float']).columns
    unwanted = ['CLIENTNUM', 'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1', 
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2']
    numerical_cols = [c for c in numerical_cols if c not in unwanted]
    categorical_cols = [c for c in categorical_cols if c not in unwanted]
    class Dropper(BaseEstimator, TransformerMixin):
        def __init__(self, columns):
            self.columns = columns 
        
        def fit(self, x, y = None):
            self.fitted_ = True
            return self 
        
        def transform(self, x):
            x = x.copy()
            if not self.columns:
                 return x
            return x.drop(columns = self.columns)
            
        ordinal = Pipeline(steps=[
            ('ord', OrdinalEncoder(categories = [enc_card], handle_unknown = 'use_encoded_value', unknown_value = np.nan)),
            ('im', SimpleImputer(strategy = 'most_frequent'))])
            
        categorical = Pipeline(steps =[
            ('enc', OneHotEncoder(drop = 'first', sparse_output = False, handle_unknown = 'ignore')),])
            
        numerical = Pipeline(steps = [
            ('scale', StandardScaler())])
            
        dropper = Pipeline(steps = [('drop', Dropper(columns = unwanted))])
        
        preprocessing = ColumnTransformer(transformers = [
            ('num', numerical, numerical_cols),
            ('cat', categorical, categorical_cols),
            ('ordinal', ordinal, enc)], verbose_feature_names_out = False, remainder = 'passthrough')
            
        preprocessing.set_output(transform = 'pandas')
        
        preprocessed = Pipeline(steps = [('drops', dropper),
        ('pre', preprocessing)])

    return preprocessed