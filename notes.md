Warum Feature Selection und Imbalance-Behandlung erst nach dem Split kommen
Kurz gesagt: Beide Schritte lernen etwas aus den Daten. Würden sie vor dem Split laufen, flösse Information aus dem Testset ins Training ein. Das nennt man Data Leakage, und das Testresultat wäre dann zu optimistisch.

Feature Selection

Methoden wie Mutual Information, F-Test, RFE, Feature Importance oder MRMR nutzen die Zielvariable injury, um Features auszuwählen.
Läuft die Auswahl über alle Daten, wählt man auch Features, die zufällig gerade im Testset gut mit injury zusammenhängen. Das Modell wirkt dann auf dem Testset besser, als es auf neuen Athleten wirklich wäre.
Das Testset soll neue, nie gesehene Daten simulieren. Darum darf es keine Entscheidung beeinflussen, auch nicht die Auswahl der Features. Es ist dasselbe Prinzip wie beim Scaler in 9.2: auf dem Training fitten, auf dem Test nur anwenden.
Imbalanced Data (Resampling)

Oversampling vor dem Split, besonders mit SMOTE, erzeugt synthetische Punkte aus Nachbarn. Diese landen dann im Train- und im Testset, sodass das Modell Testpunkte praktisch schon gesehen hat. Bei euch kommt dazu, dass benachbarte Tage fast identische Zeilen sind.
Das Test- und Validierungsset muss die echte Verteilung behalten, also ca. 1.3 % Verletzungen. Nur so sind Precision und PR-AUC realistisch. Ein künstlich balanciertes Testset würde z. B. die Precision viel zu hoch zeigen.
Darum steckt Resampling in der imblearn-Pipeline. In der Cross-Validation wird so nur die jeweilige Trainingsfold verändert.
Was vor dem Split erlaubt ist: Schritte, die das Label nicht verwenden und auf Domänenwissen beruhen. Beispiele sind das Entfernen der Zonen-Details, das Entfernen konstanter Spalten oder das Ersetzen von Platzhalterwerten durch NaN. Das Füllen fehlender Werte mit SimpleImputer lernt dagegen Mittelwerte und gehört wieder in die Pipeline.



Die Python-Umgebung des Notebooks habe ich hier im Terminal nicht gefunden, deshalb konnte ich die Daten nicht selbst laden. Die Prüfungen, die davon abhängen, sind unten als Code zum Ausführen enthalten.

# Vorschlag: Data Analysis, Data Preparation, Feature Selection (10.4) und Imbalanced Data (10.5)

## Vorab: zwei methodische Punkte, die alles Weitere bestimmen

1. **Split nach Athlet, nicht nach Zeile.** Pro Athlet gibt es eine Zeile pro Tag (42'798 Zeilen, 73 Athleten). Jede Zeile enthält ein Fenster aus 3 Wochen, das sich mit den Nachbartagen fast komplett überschneidet. Bei einem zufälligen `train_test_split` landen fast identische Zeilen im Training und im Test, und die Resultate sehen dann viel zu gut aus. Deshalb sollte jeder Split und jede Cross-Validation mit `groups=df[ATHLETE]` laufen (`GroupShuffleSplit` / `StratifiedGroupKFold`).
2. **Alles, was aus den Daten lernt, wird nur auf dem Trainingsset gefittet.** Das gilt für Scaler, Feature Selection und Resampling, gleich wie in der Lösung zu 9.2 ("fit the scaler on the training set"). Am einfachsten geht das mit einer `imblearn.pipeline.Pipeline`.

---

## 1. Data Analysis (im Stil von 9.3 EDA Penguins)

Ich würde das Kapitel wie in 9.3 in nummerierte Abschnitte gliedern. Jeder Abschnitt bekommt eine kurze Markdown-Erklärung vor dem Code. Am Schluss steht eine Tabelle "Finding → Implication". Eure Plots 1 bis 4 bleiben und werden an der passenden Stelle eingeordnet.

| # | Abschnitt | Inhalt | Status |
|---|---|---|---|
| 1 | Imports & setup | `sns.set_theme(...)`, `SEED = 42`, feste Farben für injury 0/1 | neu |
| 2 | Load & first look | `df.info()`, `df.describe().T.round(2)` | ergänzen |
| 3 | Missing values / data quality | NA, Duplikate, konstante Spalten **plus Platzhalterwerte** (siehe unten) | ergänzen |
| 4 | Class distribution | Balkendiagramm 0/1 mit Anzahlen, Verletzungen pro Athlet | euer Plot 1 |
| 5 | Univariate distributions | Histogramm + KDE pro Feature, getrennt nach injury | neu |
| 6 | Box plots | eure Plots 2 und 3 (roh und z-Wert pro Athlet) | vorhanden |
| 7 | Correlation heatmap | euer Plot 4 | vorhanden |
| 8 | Outlier detection | Z-Score und IQR wie in 9.3 | neu |
| 9 | PCA | Scree-Plot und PC1/PC2 nach injury eingefärbt | neu |
| 10 | EDA summary & implications | Tabelle wie am Ende von 9.3 | neu |

**Setup im Stil von 9.3:**
```python
sns.set_theme(style='whitegrid', palette='Set2')
SEED = 42
INJURY_COLORS = {0: '#0077BB', 1: '#CC3311'}
```

**Abschnitt 3, Platzhalterwerte prüfen.** Ich glaube, dass in diesem Datensatz fehlende Werte bei den subjektiven Angaben (exertion, training success, recovery) als `-0.01` kodiert sind, nicht als NaN. Darum findet `isna()` nichts. Das sollten ihr am Datensatz prüfen:
```python
neg = (df[feature_cols] < 0).sum()
print(neg[neg > 0])          # Spalten mit negativen (= vermutlich fehlenden) Werten
```
Wenn das zutrifft, ist das ein wichtiger Punkt für Data Preparation: entweder durch NaN ersetzen und mit `SimpleImputer` füllen, oder bewusst als eigene Information behalten.

**Abschnitt 5, Verteilungen (Muster aus 9.3):**
```python
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, ["total kms", "nr. sessions", "avg exertion",
                               "avg recovery", "nr. rest days", "max km one day"]):
    for k, grp in df.groupby(INJURY):
        grp[col].plot.hist(ax=ax, bins=30, alpha=0.4, density=True,
                           color=INJURY_COLORS[k], label=f"injury={k}")
        grp[col].plot.kde(ax=ax, color=INJURY_COLORS[k], linewidth=1.8)
    ax.set_title(col); ax.legend(fontsize=8)
plt.suptitle("Univariate distributions by injury (week 0)", fontsize=13)
plt.tight_layout(); plt.show()
```
Die Spaltennamen bitte mit `base` abgleichen. Ich kenne die genauen Namen der Recovery-/Exertion-Spalten nicht sicher.

**Abschnitt 9, PCA.** t-SNE wie in 9.3 würde ich weglassen oder nur auf einer Stichprobe rechnen. Bei 42k Zeilen ist es sehr langsam, und 9.3 warnt selbst davor (">50k rows"). PCA reicht und zeigt sehr wahrscheinlich, dass die Klassen nicht linear trennbar sind. Das ist ein gutes Argument für komplexere Modelle später.

---

## 2. Data Preparation (im Stil von 9.2 und 9.1)

```python
from sklearn.model_selection import GroupShuffleSplit

X = df[feature_cols]
y = df[INJURY]
groups = df[ATHLETE]

# 70 % train | 20 % validation | 10 % test, aufgeteilt nach Athlet (kein Leakage)
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, temp_idx = next(gss.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=1/3, random_state=SEED)
val_rel, test_rel = next(gss2.split(X.iloc[temp_idx], y.iloc[temp_idx], groups.iloc[temp_idx]))
val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
X_val,   y_val   = X.iloc[val_idx],  y.iloc[val_idx]
X_test,  y_test  = X.iloc[test_idx], y.iloc[test_idx]

for name, yy in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
    print(f"{name:10s}: {len(yy):6d} rows | injuries: {yy.sum():4d} ({yy.mean():.2%})")
```
Weil der Split nach Athlet geht, kann die Verletzungsrate zwischen den Sets schwanken. Prüft das mit dem Print oben. Ist sie stark ungleich, probiert ihr einen anderen `random_state`, oder ihr nehmt eine Fold aus `StratifiedGroupKFold` als Split.

**Skalierung (Lösung 9.2):** Ich würde den `RobustScaler` vorschlagen. Die km-Werte sind rechtsschief, und die `rel total kms`-Quotienten haben Ausreisser. Der Scaler kommt in die Pipeline und wird dadurch nur auf dem Trainingsset gefittet.

---

## 3. Feature Selection (10.4)

Wenn ihr mehrere Methoden aus 10.4 nebeneinander stellt und vergleicht, ist das gut begründbar. Alle laufen **nur auf `X_train`**.

```python
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif, f_classif, RFE
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

# a) Variance threshold: entfernt Features mit (fast) keiner Varianz
vt = VarianceThreshold(threshold=0.01).fit(X_train)
print("Low variance:", X_train.columns[~vt.get_support()].tolist())

# b) Univariate: ANOVA-F und Mutual Information
#    (chi2 aus 10.4 braucht nicht-negative Werte, daher hier nicht geeignet)
f_scores  = SelectKBest(f_classif, k="all").fit(X_train, y_train).scores_
mi_scores = mutual_info_classif(X_train, y_train, random_state=SEED)

# c) RFE mit einer logistischen Regression (class_weight wegen Imbalance)
X_tr_s = RobustScaler().fit_transform(X_train)
rfe = RFE(LogisticRegression(class_weight="balanced", max_iter=2000),
          n_features_to_select=1, step=1).fit(X_tr_s, y_train)

# d) Feature Importance mit ExtraTrees (wie in 10.4)
et = ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                          random_state=SEED, n_jobs=-1).fit(X_train, y_train)

ranking = pd.DataFrame({
    "F":        f_scores,
    "MI":       mi_scores,
    "RFE_rank": rfe.ranking_,
    "ET_imp":   et.feature_importances_,
}, index=X_train.columns)
ranking["mean_rank"] = (ranking[["F", "MI", "ET_imp"]].rank(ascending=False).mean(axis=1)
                        + ranking["RFE_rank"]) / 2
ranking.sort_values("mean_rank").head(20)
```

**e) MRMR**, das ihr schon im Notebook notiert habt, lässt sich ohne Zusatzpaket umsetzen. Relevanz ist dabei die Mutual Information mit `injury`. Redundanz ist die mittlere absolute Korrelation mit den Features, die schon gewählt sind:
```python
def mrmr(X, mi, k=15):
    mi = pd.Series(mi, index=X.columns)
    corr = X.corr().abs()
    selected = [mi.idxmax()]
    while len(selected) < k:
        rest = mi.index.difference(selected)
        score = mi[rest] - corr.loc[rest, selected].mean(axis=1)
        selected.append(score.idxmax())
    return selected

mrmr_feats = mrmr(X_train, mi_scores, k=15)
```
MRMR passt hier gut, weil die Heatmap zeigt, dass week 0/1/2 und z. B. `total kms` und `total km Z3-Z4-Z5-T1-T2` stark korreliert sind.

**Danach:** Ein Balkendiagramm wie in 10.4 zeigt `ET_imp` mit der Standardabweichung über die Bäume. Die finale Feature-Menge (z. B. Top 15 aus MRMR) prüft ihr dann im Modellkapitel gegen "alle Features" auf dem Validierungsset.

---

## 4. Imbalanced Dataset (10.5)

Rund 1.3 % sind Verletzungen. Ich würde die Struktur von 10.5 fast eins zu eins übernehmen, mit drei Anpassungen:

- **Gruppierte CV:** `StratifiedGroupKFold` statt der Standard-CV.
- **Mehr Metriken:** `balanced_accuracy`, `roc_auc` und **`average_precision`** (PR-AUC). PR-AUC ist bei 1 % Positiven die aussagekräftigste dieser Metriken.
- **Resampling nur in der Pipeline:** So wird nur die Trainingsfold verändert, nie die Validierungsfold.

```python
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def performance(name, clf, X=X_train[mrmr_feats], y=y_train, groups=g_train):
    ret = cross_validate(clf, X, y, groups=groups, cv=cv, n_jobs=-1,
                         scoring=["accuracy", "balanced_accuracy", "roc_auc", "average_precision"])
    print(f"{name:28s} acc={ret['test_accuracy'].mean():.2f} | "
          f"bal_acc={ret['test_balanced_accuracy'].mean():.2f} | "
          f"ROC-AUC={ret['test_roc_auc'].mean():.2f} | "
          f"PR-AUC={ret['test_average_precision'].mean():.3f}")

lr = lambda **kw: LogisticRegression(max_iter=2000, **kw)
rf = lambda **kw: RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                         random_state=SEED, n_jobs=-1, **kw)

experiments = {
    "Dummy (most frequent)":   DummyClassifier(strategy="most_frequent"),
    "LR":                      Pipeline([("sc", RobustScaler()), ("clf", lr())]),
    "RF":                      rf(),
    "LR + class_weight":       Pipeline([("sc", RobustScaler()), ("clf", lr(class_weight="balanced"))]),
    "RF + class_weight":       rf(class_weight="balanced_subsample"),
    "BalancedRandomForest":    BalancedRandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "Undersampling + LR":      Pipeline([("sc", RobustScaler()), ("under", RandomUnderSampler(random_state=SEED)), ("clf", lr())]),
    "SMOTE + Under + LR":      Pipeline([("sc", RobustScaler()),
                                         ("over", SMOTE(sampling_strategy=0.1, random_state=SEED)),
                                         ("under", RandomUnderSampler(sampling_strategy=0.5, random_state=SEED)),
                                         ("clf", lr())]),
}
for name, clf in experiments.items():
    performance(name, clf)
```

Zur Interpretation, z. B. als Raw/Markdown-Zellen wie in 10.5 ("=> ..."):
- Der **Dummy** liefert ca. 99 % Accuracy bei balanced accuracy 0.50. Das ist das Argument, warum ihr Accuracy nicht verwendet.
- Die PR-AUC des Dummy liegt etwa bei der Prävalenz (~0.013). Diese Basislinie ist realistisch. Werte, die nur wenig darüber liegen, sind für dieses Problem schon normal.
- Bei **SMOTE** sollte man vorsichtig sein, weil benachbarte Zeilen fast identisch sind. Synthetische Punkte zwischen zwei Tagen derselben Verletzung bringen wenig neue Information. `class_weight` oder `BalancedRandomForest` sind hier vermutlich die saubereren Varianten. Das kann man in der Diskussion erwähnen.
- **Zusätzlich:** Den Entscheidungs-Threshold auf dem Validierungsset optimieren, z. B. anhand der Precision-Recall-Kurve, statt fix 0.5 zu verwenden.
- Am Ende von 10.5 ruft die Lösung `performance(clf)` statt `performance(pipeline)` auf. Diesen Fehler bitte nicht übernehmen, im Code oben ist er korrigiert.

---

Soll ich diese Zellen direkt in [CO2_Project_Margomenos_Heim.ipynb](Project/CO2_Project_Margomenos_Heim.ipynb) einfügen, mit Markdown-Erklärungen auf Englisch passend zum Rest des Notebooks?












Vorschlag für die Modelle
Laut Aufgabenstellung braucht ihr ein Baseline-Modell und zwei komplexere Ansätze.

Baseline: LogisticRegression(class_weight="balanced") mit StandardScaler und L2-Regularisierung, C getuned. Sie ist einfach und interpretierbar, über die Koeffizienten seht ihr direkt, welche Trainingsindikatoren das Risiko erhöhen. Das passt zu eurer Fragestellung.
BalancedRandomForestClassifier. Er war in euren Experimenten schon der beste. Durch Undersampling in jedem Baum kommt er gut mit 1.3 % Verletzungen zurecht.
HistGradientBoostingClassifier(class_weight="balanced"), als Hauptmodell empfohlen.
Er stammt direkt aus sklearn und entspricht dem Gradient Boosting aus Skript 8.4.
Er ist unempfindlich gegen schiefe Verteilungen und Ausreisser, ihr braucht also keinen Scaler.
Er kann nichtlineare Wechselwirkungen lernen, etwa „hohe Last bei schlechter Erholung“. In der EDA trennt kein Feature allein die Klassen.
Er ist auf 40k Zeilen schnell und hat Early Stopping eingebaut.
Tunen würdet ihr mit RandomizedSearchCV und scoring="average_precision" die Parameter max_depth, learning_rate, max_iter, min_samples_leaf und l2_regularization.
Wenn das Modell steht, lassen sich die wichtigsten Risikofaktoren mit SHAP (Kapitel 10.2) gut erklären.

Rechnet damit, dass die Werte niedrig bleiben. Eine ROC-AUC von etwa 0.65 ist bei neuen Athleten realistisch. Diskutiert das ehrlich, das ist kein Fehler eurer Arbeit.

Mein Testskript liegt unter C:\Users\anika\AppData\Local\Temp\claude\039e37d5eae60171\dc9625eb-8c38-4c26-95e0-3c1d43f3da59\scratchpad\check.py. Soll ich die Korrekturen direkt ins Notebook einbauen?