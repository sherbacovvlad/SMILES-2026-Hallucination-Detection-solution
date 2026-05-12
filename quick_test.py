import pandas as pd
import matplotlib.pyplot as plt
import os
os.makedirs('results', exist_ok=True)
pd.DataFrame({'test': [1]}).to_csv('results/results.csv')
plt.plot([0,1]); plt.savefig('results/roc.png')
print("Файлы созданы!")