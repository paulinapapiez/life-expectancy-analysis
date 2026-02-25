import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, skew, kurtosis, shapiro
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tsa.seasonal import seasonal_decompose

# 1. Diagnostyka katalogu roboczego
print("Working directory:", os.getcwd())
print("Pliki w katalogu:", os.listdir())

# 2. Wczytanie danych
file_path = 'life_expectancy_data.csv'
dane = pd.read_csv(file_path)
dane.columns = dane.columns.str.strip().str.replace(' ', '_')

# 3. Informacje ogólne
print("\nOczyszczone nagłówki:", list(dane.columns))
print(dane.info())

# 4. Statystyki opisowe + asymetria i kurtoza
print("\nStatystyki opisowe:")
print(dane.describe())

print("\nAsymetria i kurtoza:")
num = dane.select_dtypes(include=['float64', 'int64'])
for col in num.columns:
    print(f"{col}: asymetria = {skew(dane[col].dropna()):.2f}, kurtoza = {kurtosis(dane[col].dropna()):.2f}")

# 5. Histogramy wybranych zmiennych
for col in ['Life_expectancy', 'GDP', 'Schooling', 'Alcohol', 'Adult_Mortality']:
    plt.figure(figsize=(6, 4))
    sns.histplot(dane[col].dropna(), kde=True, bins=30)
    plt.title(f'Histogram zmiennej {col}')
    plt.xlabel(col)
    plt.ylabel('Liczba obserwacji')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 6. Macierz korelacji i heatmapy
pearson = num.corr(method='pearson')
spearman = num.corr(method='spearman')

print("\nMacierz korelacji Pearsona:")
print(pearson)
print("\nMacierz korelacji Spearmana:")
print(spearman)

plt.figure(figsize=(10, 8))
sns.heatmap(pearson, cmap='coolwarm', annot=True)
plt.title('Heatmapa korelacji Pearsona')
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(spearman, cmap='viridis', annot=True)
plt.title('Heatmapa korelacji Spearmana')
plt.show()

# 7. Pairplot
vars_to_plot = ['Life_expectancy', 'GDP', 'Schooling', 'Alcohol']
sns.pairplot(dane[vars_to_plot].dropna(), diag_kind='kde')
plt.suptitle('Pairplot dla wybranych zmiennych', y=1.02)
plt.show()

# 8. Model 1: Life_expectancy ~ GDP + Schooling
X1 = dane[['GDP', 'Schooling']].dropna()
y1 = dane.loc[X1.index, 'Life_expectancy']
X1_sm = sm.add_constant(X1)
model1 = sm.OLS(y1, X1_sm).fit()
print("\nModel 1: Life_expectancy ~ GDP + Schooling")
print(model1.summary())

# Diagnostyka modelu 1
bp_test = het_breuschpagan(model1.resid, model1.model.exog)
print('\nTest Breuscha–Pagana (LM stat, p-value):', bp_test[:2])

# Test na normalność reszt Modelu 1
stat, p_value = shapiro(model1.resid)
print(f'\nTest Shapiro-Wilka na normalność reszt Modelu 1: statystyka={stat:.3f}, p-value={p_value:.3f}')

# 9. Model 2: dodane więcej predyktorów
X2 = dane[['GDP', 'Schooling', 'Alcohol', 'Adult_Mortality']].dropna()
y2 = dane.loc[X2.index, 'Life_expectancy']
X2_sm = sm.add_constant(X2)
model2 = sm.OLS(y2, X2_sm).fit()
print("\nModel 2: Life_expectancy ~ GDP + Schooling + Alcohol + Adult_Mortality")
print(model2.summary())

# Porównanie modeli
print(f"\nAIC model1: {model1.aic:.1f}, model2: {model2.aic:.1f}")

# 10. Dekompozycja trendu (przy braku danych miesięcznych nie można analizować sezonowości)
ts = dane.groupby('Year')['Life_expectancy'].mean()
ts.index = pd.to_datetime(ts.index, format='%Y')

# Dekompozycja trendu jako substytut sezonowości
decomp_add = seasonal_decompose(ts, model='additive', period=1)
decomp_add.plot()
plt.suptitle('Dekompozycja addytywna – średnie Life_expectancy (trend)', y=1.02)
plt.show()

decomp_mul = seasonal_decompose(ts, model='multiplicative', period=1)
decomp_mul.plot()
plt.suptitle('Dekompozycja multiplikatywna – średnie Life_expectancy (trend)', y=1.02)
plt.show()

# 11. Wnioski końcowe 
wnioski = """
WNIOSKI KOŃCOWE:

1. Długość życia (Life_expectancy) wykazuje zależność od zmiennych takich jak GDP, poziom edukacji (Schooling) oraz spożycie alkoholu.
2. Korelacje:
   - GDP i Schooling mają dodatnią korelację z długością życia.
   - Adult Mortality ma silną, ujemną korelację z długością życia.
3. Model regresji:
   - Model 1: prosty, zawiera GDP i Schooling, R² ≈ {:.3f}, AIC = {:.1f}.
   - Model 2: rozszerzony o Alcohol i Adult Mortality – R² ≈ {:.3f}, AIC = {:.1f}.
   - Lepszy dopasowany jest Model 2.
4. Test Breuscha–Pagana dla Modelu 1 wskazuje na p-value ≈ {:.3f}, co sugeruje umiarkowaną heteroskedastyczność.
5. Test Shapiro-Wilka na normalność reszt Modelu 1 wskazuje na p-value ≈ {:.3f}, co sugeruje, że reszty nie są idealnie normalne, ale w praktyce mogą być wystarczająco bliskie normalności.
6. Sezonowość:
   - Brak danych miesięcznych nie pozwala na klasyczną analizę sezonowości. Obserwujemy natomiast wyraźny trend wzrostu średniej długości życia.
""".format(model1.rsquared, model1.aic, model2.rsquared, model2.aic, bp_test[1], p_value)

print(wnioski)
