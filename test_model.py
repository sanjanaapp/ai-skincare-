import sys
sys.stdout.reconfigure(encoding='utf-8')


from datasets import load_dataset
from model import build_similarity, recommend

# Load dataset
ds = load_dataset("yavuzyilmaz/cosmetic-ingredients")
df = ds["train"].to_pandas()

# Build similarity matrix
similarity = build_similarity(df)

# Choose a test ingredient
ingredient_name = "Glycerin"

print("Selected Ingredient:", ingredient_name)
print("\nRecommended Similar Ingredients:\n")

result = recommend(ingredient_name, df, similarity)
print(result[['ingredient']])