import pandas as pd

path = "/Users/anamikayadav737/Desktop/Gen-Ai/genAi3Dec/sample pdf/DSA_Tree_Tracker.xlsx"
df = pd.read_excel(path)
print(df)

print(dir(pd))


sheets = pd.read_excel(path , sheet_name=None)

print(sheets.keys)