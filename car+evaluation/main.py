
import pandas as pd
from itertools import combinations
from sklearn.model_selection import train_test_split

#  Load the data 
cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car.data", names=cols)
print(df.shape)

# Split into train and test 
train, test = train_test_split(
    df, test_size=0.3, random_state=42, stratify=df["class"]
)
print("Train:", len(train), "| Test:", len(test))

# Find rules in the TRAINING data 
features = cols[:-1]

def find_rules(train, min_support=20, min_purity=0.95):
    found = []
    for n in (1, 2):                      # single conditions, then pairs
        for combo in combinations(features, n):
            for values, group in train.groupby(list(combo)):
                values = values if isinstance(values, tuple) else (values,)
                purity = group["class"].value_counts(normalize=True)
                if len(group) >= min_support and purity.iloc[0] >= min_purity:
                    found.append((combo, values, purity.index[0],
                                  len(group), round(purity.iloc[0], 3)))
    return found

rules = find_rules(train)
for r in sorted(rules, key=lambda x: -x[3]):
    print(r)

def unacc_rules(row):
    return (row["safety"] == "low" or row["persons"] == "2"
            or (row["buying"] == "vhigh" and row["maint"] in ("vhigh", "high"))
            or (row["buying"] == "high" and row["maint"] == "vhigh"))

rest = train[~train.apply(unacc_rules, axis=1)]
print("Rows left:", len(rest))
print(rest["class"].value_counts())
def find_rules2(data, max_n=3, min_support=5, min_purity=0.9):
    found = []
    for n in range(1, max_n + 1):
        for combo in combinations(features, n):
            for values, group in data.groupby(list(combo)):
                values = values if isinstance(values, tuple) else (values,)
                purity = group["class"].value_counts(normalize=True)
                if len(group) >= min_support and purity.iloc[0] >= min_purity:
                    found.append((purity.index[0], combo, values,
                                  len(group), round(float(purity.iloc[0]), 3)))
    return found

for r in sorted(find_rules2(rest), key=lambda x: (x[0], -x[3])):
    print(r)

print("\n--- Leftover cars: feature vs class ---")
for col in features:
    print(pd.crosstab(rest[col], rest["class"]))
    print()

vg = rest[(rest["safety"] == "high")
          & (rest["buying"].isin(["low", "med"]))
          & (rest["lug_boot"].isin(["med", "big"]))]
print("\nvgood candidate:", len(vg))
print(vg["class"].value_counts())

vg2 = vg[vg["maint"].isin(["low", "med"])]
print("\nvgood candidate + maint low/med:", len(vg2))
print(vg2["class"].value_counts())

g = rest[(rest["buying"].isin(["low", "med"]))
         & (rest["maint"].isin(["low", "med"]))
         & ~rest.index.isin(vg2.index)]
print("\ngood candidate:", len(g))
print(g["class"].value_counts())