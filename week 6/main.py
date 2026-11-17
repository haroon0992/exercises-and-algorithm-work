import pandas as pd
# loading practice
# using pandas to import
df = pd.read_excel("car_data1.xlsx", index_col=0)

# using daaframes and series
print("Type of df:", type(df))                 
print("Type of df['class']:", type(df["class"]))  
print("Shape:", df.shape)
print(df.head())
print("Columns:", list(df.columns))
print(df.dtypes)
print(df["class"].unique())
print(df["safety"].value_counts())
print(df.iloc[0])                               

# -filtering rows and columns
print(df[df["safety"] == "low"].head())         
print(df[["buying", "class"]].head())           

# Missing and inconsistent values 
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
for col in df.columns:
    print(col, df[col].unique())                

# simple basic rules using rule based
def simple_rule(row):
    if row["safety"] == "low" or row["persons"] == "2":
        return "unacc"
    return "unknown"

df["predicted"] = df.apply(simple_rule, axis=1)
print(df["predicted"].value_counts())