import pandas as pd
from itertools import combinations
from sklearn.model_selection import train_test_split

#Loading the data 
cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
df = pd.read_csv("car.data", names=cols)
print(df.shape)

#Splittimg into train and test 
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
from sklearn.metrics import classification_report, confusion_matrix

def algo1(row):
    #unacc rules (found by the search, 100% pure on the training set
    if row["safety"] == "low":
        return "unacc"
    if row["persons"] == "2":
        return "unacc"
    if row["buying"] == "vhigh" and row["maint"] in ("vhigh", "high"):
        return "unacc"
    if row["buying"] == "high" and row["maint"] == "vhigh":
        return "unacc"
    if (row["buying"] in ("high", "vhigh") and row["safety"] == "med"
            and row["lug_boot"] == "small"):
        return "unacc"

    #acc rule = expensive cars (no good or vgood among them in the crosstab)
    if row["buying"] in ("high", "vhigh"):
        return "acc"

    #vgood rule (80% pure on the leftover training cars
    if (row["safety"] == "high" and row["buying"] in ("low", "med")
            and row["maint"] in ("low", "med")
            and row["lug_boot"] in ("med", "big")):
        return "vgood"

    #good rule .weak, about 46% pure
    if row["buying"] in ("low", "med") and row["maint"] in ("low", "med"):
        return "good"

    return "acc"   # default

labels = ["unacc", "acc", "good", "vgood"]

print("\n=== Algorithm 1: TRAIN ===")
pred_train = train.apply(algo1, axis=1)
print(classification_report(train["class"], pred_train, labels=labels, zero_division=0))
print(confusion_matrix(train["class"], pred_train, labels=labels))
train2 = train.copy()
train2["pred"] = pred_train
wrong = train2[train2["class"] != train2["pred"]]

for (t, p), g in wrong.groupby(["class", "pred"]):
    print(f"\nTRUE {t} -> PREDICTED {p}: {len(g)} cars")
    for col in features:
        print(col, g[col].value_counts().to_dict())

def algo1_v2(row):
    #new unacc rules found in the search output
    if row["doors"] == "2" and row["persons"] == "more" and row["lug_boot"] == "small":
        return "unacc"
    if row["maint"] == "vhigh" and row["lug_boot"] == "small" and row["safety"] == "med":
        return "unacc"
    return algo1(row)   #then all the original rules

print("\n=== Algorithm 1 v2: TRAIN ===")
pred_train2 = train.apply(algo1_v2, axis=1)
print(classification_report(train["class"], pred_train2, labels=labels, zero_division=0))
print(confusion_matrix(train["class"], pred_train2, labels=labels))
pg = train[train.apply(algo1_v2, axis=1) == "good"]
print(pd.crosstab([pg["buying"], pg["maint"]], pg["class"]))
print(pd.crosstab(pg["safety"], pg["class"]))
print(pd.crosstab(pg["persons"], pg["class"]))

def algo1_v3(row):
    pred = algo1_v2(row)
    #new rule, med buying + med maint is never "good" in the training data
    if pred == "good" and row["buying"] == "med" and row["maint"] == "med":
        return "acc"
    return pred

print("\n=== Algorithm 1 v3: TRAIN ===")
pred_train3 = train.apply(algo1_v3, axis=1)
print(classification_report(train["class"], pred_train3, labels=labels, zero_division=0))
print(confusion_matrix(train["class"], pred_train3, labels=labels))

#check 1=could "maint=high" cars with buying=low, safety=high be vgood?
c1 = train[(train["buying"] == "low") & (train["maint"] == "high") & (train["safety"] == "high")]
print("\nCheck 1:", len(c1))
print(c1["class"].value_counts())

#check 2, among cars the vgood rule predicts, what separates good from vgood?/
vp = train[train.apply(algo1_v3, axis=1) == "vgood"]
print("\nCheck 2: predicted vgood:", len(vp))
print(pd.crosstab(vp["lug_boot"], vp["class"]))
print(pd.crosstab(vp["maint"], vp["class"]))

print("\n=== FINAL: Algorithm 1 v3 on TEST set ===")
pred_test = test.apply(algo1_v3, axis=1)
print(classification_report(test["class"], pred_test, labels=labels, digits=3, zero_division=0))
print(confusion_matrix(test["class"], pred_test, labels=labels))

#baseline for comparison, always predicts the most common training class
base = [train["class"].mode()[0]] * len(test)
print("\n=== Baseline: always predict unacc, TEST ===")
print(classification_report(test["class"], base, labels=labels, digits=3, zero_division=0))

def learn_rules(data, max_conds=3, min_support=5, min_purity=0.9, max_rules=15):
    rules = []
    remaining = data.copy()
    while len(remaining) > 0 and len(rules) < max_rules:
        best, best_score = None, 0
        for n in range(1, max_conds + 1):
            for combo in combinations(features, n):
                for values, g in remaining.groupby(list(combo)):
                    values = values if isinstance(values, tuple) else (values,)
                    vc = g["class"].value_counts()
                    correct = vc.iloc[0]
                    if len(g) >= min_support and correct / len(g) >= min_purity:
                        if correct > best_score:      #strictly greater,so shorter rules win ties
                            best, best_score = (combo, values, vc.index[0]), correct
        if best is None:
            break
        rules.append(best)
        combo, values, cls = best
        mask = pd.Series(True, index=remaining.index)
        for f, v in zip(combo, values):
            mask &= remaining[f] == v
        remaining = remaining[~mask]
    default = remaining["class"].mode()[0] if len(remaining) else data["class"].mode()[0]
    return rules, default

def algo2(row):
    for combo, values, cls in rules2:
        if all(row[f] == v for f, v in zip(combo, values)):
            return cls
    return default2

rules2, default2 = learn_rules(train)
print("\nAlgorithm 2 learned", len(rules2), "rules. Default:", default2)
for r in rules2:
    print(r)

print("\n=== Algorithm 2: TRAIN ===")
pred_train_a2 = train.apply(algo2, axis=1)
print(classification_report(train["class"], pred_train_a2, labels=labels, digits=3, zero_division=0))
print(confusion_matrix(train["class"], pred_train_a2, labels=labels))

from sklearn.metrics import f1_score, recall_score

print("\n=== Algorithm 2 settings (TRAIN only) ===")
print("min_purity  max_rules  rules  macro-F1  good-recall  vgood-recall")
for purity in (0.9, 0.75, 0.6):
    for mr in (15, 25):
        r2, d2 = learn_rules(train, min_purity=purity, max_rules=mr)
        rules2, default2 = r2, d2          #algo2 reads these
        p = train.apply(algo2, axis=1)
        mf1 = f1_score(train["class"], p, labels=labels, average="macro", zero_division=0)
        rc = recall_score(train["class"], p, labels=labels, average=None, zero_division=0)
        print(f"{purity:10} {mr:10} {len(r2):6} {mf1:9.3f} {rc[2]:12.3f} {rc[3]:13.3f}")

rules2, default2 = learn_rules(train, min_purity=0.75, max_rules=25)
print("\nFINAL Algorithm 2:", len(rules2), "rules | default:", default2)
for r in rules2:
    print(r)

print("\n=== FINAL: Algorithm 2 on TEST set ===")
pred_test2 = test.apply(algo2, axis=1)
print(classification_report(test["class"], pred_test2, labels=labels, digits=3, zero_division=0))
print(confusion_matrix(test["class"], pred_test2, labels=labels))

print("\n=== TEST SUMMARY: macro-F1 | good recall | vgood recall | accuracy ===")
for name, p in [("Baseline", base), ("Algorithm 1 v3", pred_test), ("Algorithm 2", pred_test2)]:
    mf1 = f1_score(test["class"], p, labels=labels, average="macro", zero_division=0)
    rc = recall_score(test["class"], p, labels=labels, average=None, zero_division=0)
    acc = (test["class"].values == pd.Series(p, index=test.index).values).mean()
    print(f"{name:16} {mf1:.3f} | {rc[2]:.3f} | {rc[3]:.3f} | {acc:.3f}")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

#figure 1 class distribution
counts = df["class"].value_counts().reindex(labels)
plt.figure(figsize=(6, 4))
bars = plt.bar(labels, counts.values, color="#4C72B0")
for b, c in zip(bars, counts.values):
    plt.text(b.get_x() + b.get_width() / 2, c + 15, str(c), ha="center")
plt.xlabel("Class")
plt.ylabel("Number of cars")
plt.title("Class distribution of the Car Evaluation dataset")
plt.tight_layout()
plt.savefig("fig1_class_distribution.png", dpi=200)
plt.show()

#figure 2,confusion matrices (test set)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, preds, title in [(axes[0], pred_test, "Algorithm 1 (hand-written)"),
                         (axes[1], pred_test2, "Algorithm 2 (auto induced)")]:
    ConfusionMatrixDisplay.from_predictions(
        test["class"], preds, labels=labels, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
plt.tight_layout()
plt.savefig("fig2_confusion_matrices.png", dpi=200)
plt.show()

#figure 3 per-class F1 (test set)
systems = [("Baseline", base), ("Algorithm 1", pred_test), ("Algorithm 2", pred_test2)]
x = np.arange(len(labels))
w = 0.26
plt.figure(figsize=(8, 4.5))
for i, (name, p) in enumerate(systems):
    f1s = f1_score(test["class"], p, labels=labels, average=None, zero_division=0)
    plt.bar(x + (i - 1) * w, f1s, w, label=name)
plt.xticks(x, labels)
plt.ylim(0, 1.05)
plt.xlabel("Class")
plt.ylabel("F1-score")
plt.title("Per-class F1-score on the test set")
plt.legend()
plt.tight_layout()
plt.savefig("fig3_per_class_f1.png", dpi=200)
plt.show()