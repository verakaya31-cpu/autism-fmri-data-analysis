import pandas as pd
import matplotlib.pyplot as plt
from nilearn.datasets import fetch_abide_pcp

# Fetch real ABIDE autism fMRI dataset metadata
abide = fetch_abide_pcp(
    n_subjects=40,
    pipeline="cpac",
    derivatives=["rois_cc200"],
    quality_checked=True
)

# Phenotypic data
phenotypic = pd.DataFrame(abide.phenotypic)

# Keep useful columns
df = phenotypic[["DX_GROUP", "AGE_AT_SCAN", "SEX", "FIQ"]].copy()

# Rename diagnosis
df["Diagnosis"] = df["DX_GROUP"].map({1: "Autism", 2: "Control"})

print(df.head())
print("\nDataset shape:")
print(df.shape)

print("\nDiagnosis counts:")
print(df["Diagnosis"].value_counts())

print("\nAverage age by diagnosis:")
print(df.groupby("Diagnosis")["AGE_AT_SCAN"].mean())
print("\nAverage IQ by diagnosis:")
print(df.groupby("Diagnosis")["FIQ"].mean())

# Plot diagnosis counts
df["Diagnosis"].value_counts().plot(kind="bar")

plt.title("ABIDE Dataset: Autism vs Control Participants")
plt.xlabel("Diagnosis Group")
plt.ylabel("Number of Participants")
plt.tight_layout()
plt.show()
