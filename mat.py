import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import numpy as np
from matplotlib.ticker import MaxNLocator

# ---------- CONFIG ----------
CSV_FILENAME = "World-happiness-report-updated_2024.csv"  # change if needed
SAVE_DIR = "charts"
# ----------------------------

# Step 1: Load dataset
if not os.path.exists(CSV_FILENAME):
    print(f"❌ File '{CSV_FILENAME}' not found in {os.getcwd()}")
    sys.exit(1)

df = pd.read_csv(CSV_FILENAME, encoding='latin-1')
df.columns = [c.strip() for c in df.columns]

# Step 2: Rename columns (if present)
rename_map = {
    'Country name': 'Country',
    'year': 'Year',
    'Life Ladder': 'Life_Ladder',
    'Log GDP per capita': 'Log_GDP_per_capita',
    'Social support': 'Social_support',
    'Healthy life expectancy at birth': 'Healthy_life_expectancy',
    'Freedom to make life choices': 'Freedom',
    'Generosity': 'Generosity',
    'Perceptions of corruption': 'Perceptions_of_corruption',
    'Positive affect': 'Positive_affect',
    'Negative affect': 'Negative_affect'
}
df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

# Preview
print("\n📄 Preview of Data:")
print(df.head())

# Ensure required columns exist and convert types
required = ['Country', 'Year', 'Life_Ladder']
for r in required:
    if r not in df.columns:
        print(f"❌ Required column missing: {r}")
        sys.exit(1)

df['Year'] = pd.to_numeric(df['Year'], errors='coerce').astype('Int64')
df['Life_Ladder'] = pd.to_numeric(df['Life_Ladder'], errors='coerce')

# optional numeric conversions
optional_numeric = ['Log_GDP_per_capita', 'Social_support', 'Healthy_life_expectancy',
                    'Freedom', 'Generosity', 'Perceptions_of_corruption',
                    'Positive_affect', 'Negative_affect']
for col in optional_numeric:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# drop rows missing essentials
df = df.dropna(subset=['Country', 'Year', 'Life_Ladder'])

if df.empty:
    print("❌ No data after cleaning.")
    sys.exit(1)

# pick latest year and filter
latest_year = int(df['Year'].max())
data_year = df[df['Year'] == latest_year].copy()
if data_year.empty:
    latest_year = int(df.loc[df['Life_Ladder'].notna(), 'Year'].max())
    data_year = df[df['Year'] == latest_year].copy()

print(f"\n✅ Using latest year: {latest_year} (records: {len(data_year)})")

# prepare save directory
os.makedirs(SAVE_DIR, exist_ok=True)

def save_and_show(fig, fname):
    path = os.path.join(SAVE_DIR, fname)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {path}")
    plt.show()
    plt.close(fig)

# ---------------- Chart A: Top 10 Happiest Countries (barh) ----------------
top10 = data_year.sort_values('Life_Ladder', ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10,6))
ax.barh(top10['Country'][::-1], top10['Life_Ladder'][::-1])
ax.set_title(f"Top 10 Happiest Countries ({latest_year})")
ax.set_xlabel("Happiness Score (Life Ladder)")
ax.set_ylabel("Country")
plt.tight_layout()
save_and_show(fig, f"chart_top10_happiest_{latest_year}.png")
top10[['Country','Life_Ladder']].to_csv(os.path.join(SAVE_DIR, f"top10_happiest_{latest_year}.csv"), index=False)

# ---------------- Chart B: Bubble Chart (Life Ladder vs Social Support; size = GDP) ----------------
if ('Social_support' in data_year.columns) and ('Log_GDP_per_capita' in data_year.columns):
    bc = data_year.dropna(subset=['Social_support','Log_GDP_per_capita','Life_Ladder']).copy()
    if not bc.empty:
        # create positive size values for bubbles
        gdp = bc['Log_GDP_per_capita'].values
        gdp_shift = gdp - np.nanmin(gdp) + 0.1
        sizes = (gdp_shift / np.nanmax(gdp_shift)) * 1000  # scale
        fig, ax = plt.subplots(figsize=(10,7))
        sc = ax.scatter(bc['Social_support'], bc['Life_Ladder'], s=sizes, alpha=0.6, edgecolors='w')
        ax.set_title(f"Life Ladder vs Social Support (bubble size = GDP) - {latest_year}")
        ax.set_xlabel("Social Support")
        ax.set_ylabel("Happiness Score (Life Ladder)")
        ax.grid(True)
        # annotate top few
        for _, row in bc.sort_values('Life_Ladder', ascending=False).head(8).iterrows():
            ax.annotate(row['Country'], (row['Social_support'], row['Life_Ladder']), fontsize=8, xytext=(5,2), textcoords='offset points')
        plt.tight_layout()
        save_and_show(fig, f"chart_bubble_socialsupport_gdp_{latest_year}.png")
    else:
        print("ℹ Bubble chart skipped: no complete rows for Social_support+GDP.")
else:
    print("ℹ Bubble chart skipped: 'Social_support' or 'Log_GDP_per_capita' missing.")

# ---------------- Chart C: Histogram of Life_Ladder (Distribution) ----------------
fig, ax = plt.subplots(figsize=(9,6))
ax.hist(data_year['Life_Ladder'].dropna(), bins=12, edgecolor='black')
ax.set_title(f"Distribution of Happiness Scores ({latest_year})")
ax.set_xlabel("Life Ladder (Happiness Score)")
ax.set_ylabel("Number of Countries")
ax.grid(axis='y', alpha=0.7)
plt.tight_layout()
save_and_show(fig, f"chart_hist_lifeladder_{latest_year}.png")

# ---------------- Chart D: Boxplot of Life_Ladder by GDP Quartile ----------------
if 'Log_GDP_per_capita' in data_year.columns:
    box_df = data_year.dropna(subset=['Log_GDP_per_capita','Life_Ladder']).copy()
    if not box_df.empty:
        # create GDP quartile groups
        try:
            box_df['GDP_quartile'] = pd.qcut(box_df['Log_GDP_per_capita'], 4, labels=['Q1_low','Q2','Q3','Q4_high'])
        except ValueError:
            # fallback: use cut if qcut fails
            box_df['GDP_quartile'] = pd.cut(box_df['Log_GDP_per_capita'], 4, labels=['Q1_low','Q2','Q3','Q4_high'])
        groups = [group['Life_Ladder'].values for name, group in box_df.groupby('GDP_quartile', sort=True)]
        labels = sorted(box_df['GDP_quartile'].unique(), key=lambda x: str(x))
        fig, ax = plt.subplots(figsize=(9,6))
        ax.boxplot(groups, labels=labels, patch_artist=True)
        ax.set_title(f"Happiness Distribution by GDP Quartile ({latest_year})")
        ax.set_xlabel("GDP Quartile (Log GDP per capita)")
        ax.set_ylabel("Life Ladder (Happiness)")
        ax.grid(axis='y', alpha=0.6)
        plt.tight_layout()
        save_and_show(fig, f"chart_boxplot_gdpquartile_{latest_year}.png")
    else:
        print("ℹ Boxplot skipped: not enough rows after dropping NaNs for GDP and Life_Ladder.")
else:
    print("ℹ Boxplot skipped: 'Log_GDP_per_capita' missing.")

# ---------------- Chart E: Correlation Heatmap ----------------
numeric_cols = ['Life_Ladder','Log_GDP_per_capita','Social_support','Healthy_life_expectancy','Freedom','Generosity','Perceptions_of_corruption','Positive_affect','Negative_affect']
num_avail = [c for c in numeric_cols if c in data_year.columns]
if len(num_avail) >= 2:
    corr = data_year[num_avail].corr()
    fig, ax = plt.subplots(figsize=(8,6))
    cax = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, interpolation='none')
    fig.colorbar(cax, label='Correlation')
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title("Correlation Heatmap of Happiness Factors")
    plt.tight_layout()
    save_and_show(fig, f"chart_corr_heatmap_{latest_year}.png")
else:
    print("ℹ Heatmap skipped: not enough numeric columns available.")

# Final: Save a small summary CSV with columns used
summary_cols = [c for c in ['Country','Year','Life_Ladder','Log_GDP_per_capita','Social_support','Healthy_life_expectancy','Freedom','Generosity','Perceptions_of_corruption'] if c in data_year.columns]
data_year[summary_cols].to_csv(os.path.join(SAVE_DIR, f"summary_{latest_year}.csv"), index=False)
print(f"\n✅ Summary CSV saved: {os.path.join(SAVE_DIR, f'summary_{latest_year}.csv')}")
print("\n✅ All requested (distinct) charts processed. Check the 'charts' folder.")