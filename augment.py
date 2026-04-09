import pandas as pd
from sklearn.utils import resample

# Load original data
df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")

# Separate classes
df_0 = df[df.DEATH_EVENT == 0]
df_1 = df[df.DEATH_EVENT == 1]

# Upsample minority class
df_1_upsampled = resample(df_1,
                         replace=True,
                         n_samples=300,
                         random_state=42)

# Combine
df_new = pd.concat([df_0, df_1_upsampled])

# Save new dataset
df_new.to_csv("data/augmented_data.csv", index=False)

print("New dataset shape:", df_new.shape)