import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# ==========================
# CONFIGURAÇÕES INICIAIS
# ==========================
n = 5000  # número de registros
np.random.seed(42)
random.seed(42)

def rand_icd():
    codes = ['I10','E11','J18','K35','N39','I21','G40','M54','S72','C50']
    return random.choice(codes)

# ==========================
# VARIÁVEIS DEMOGRÁFICAS
# ==========================
ages = np.random.randint(18, 95, size=n)
sex = np.random.choice(['M','F'], size=n, p=[0.48,0.52])
diabetes = np.random.binomial(1, 0.22, size=n)
hypertension = np.random.binomial(1, 0.45, size=n)
heart_disease = np.random.binomial(1, 0.15, size=n)

# ==========================
# HISTÓRICO E INTERNAÇÃO
# ==========================
num_prior_adm = np.random.poisson(0.8, size=n)
length_of_stay = np.clip(np.random.exponential(scale=4, size=n).astype(int) + 1, 1, 60)

hemoglobin = np.round(np.random.normal(13.5, 1.8, size=n),1)
creatinine = np.round(np.random.lognormal(mean=np.log(0.9), sigma=0.3, size=n),2)

bp_sys = np.round(np.random.normal(128,15,size=n)).astype(int)
bp_dias = np.round(np.random.normal(78,10,size=n)).astype(int)
heart_rate = np.round(np.random.normal(78,12,size=n)).astype(int)

procedures_count = np.random.poisson(0.6, size=n)
medication_count = np.clip(np.random.poisson(4, size=n), 0, 30)

discharge_disp = np.random.choice(
    ['home','home_with_support','rehab','long_term_care','death'],
    size=n,
    p=[0.65,0.12,0.12,0.10,0.01]
)

followup_7days = np.where(
    discharge_disp=='home',
    np.random.binomial(1,0.35,size=n),
    np.random.binomial(1,0.55,size=n)
)

primary_diag = [rand_icd() for _ in range(n)]

# ==========================
# CÁLCULO DE RISCO
# ==========================
risk_score = (
    0.02*(ages-50) + 
    0.8*diabetes + 
    0.7*hypertension + 
    1.2*heart_disease +
    0.4*num_prior_adm +
    0.06*length_of_stay +
    0.15*(procedures_count) -
    0.6*followup_7days +
    0.3*(discharge_disp!='home').astype(int)
)

def sigmoid(x):
    return 1/(1+np.exp(-x))

baseline = -2.0
prob = sigmoid(baseline + risk_score/3.0)

# Criar rótulos com ~15% positivos
y = np.random.binomial(1, prob)

current_rate = y.mean()
target = 0.15

if current_rate < target:
    deficit = int((target - current_rate)*n)
    candidates = np.argsort(-prob)
    flipped = 0
    idx = 0
    while flipped < deficit and idx < n:
        i = candidates[idx]
        if y[i]==0:
            y[i]=1
            flipped +=1
        idx +=1

elif current_rate > target:
    surplus = int((current_rate - target)*n)
    candidates = np.argsort(prob)
    flipped = 0
    idx = 0
    while flipped < surplus and idx < n:
        i = candidates[idx]
        if y[i]==1:
            y[i]=0
            flipped +=1
        idx +=1


df = pd.DataFrame({
    'patient_id': [f'P{100000+i}' for i in range(n)],
    'age': ages,
    'sex': sex,
    'diabetes': diabetes,
    'hypertension': hypertension,
    'heart_disease': heart_disease,
    'num_prior_admissions': num_prior_adm,
    'length_of_stay_days': length_of_stay,
    'hemoglobin_g_dL': hemoglobin,
    'creatinine_mg_dL': creatinine,
    'bp_systolic': bp_sys,
    'bp_diastolic': bp_dias,
    'heart_rate_bpm': heart_rate,
    'procedures_count': procedures_count,
    'medication_count': medication_count,
    'discharge_disposition': discharge_disp,
    'followup_within_7days': followup_7days,
    'primary_diagnosis_code': primary_diag,
    'readmitted_30d': y
})

# ==========================
# DATAS REALISTAS
# ==========================
start_date = datetime(2023,1,1)
admission_offsets = np.random.randint(0, 365*2, size=n)

df['admission_date'] = [
    (start_date + timedelta(days=int(x))).strftime('%Y-%m-%d')
    for x in admission_offsets
]

df['discharge_date'] = (
    pd.to_datetime(df['admission_date']) +
    pd.to_timedelta(df['length_of_stay_days'], unit='D')
).dt.strftime('%Y-%m-%d')

# ==========================
# SALVAR CSV
# ==========================
output_path = "readmission_synthetic.csv"
df.to_csv(output_path, index=False)

print("Dataset gerado com sucesso!")
print(f"Arquivo salvo em: {output_path}")
print(df.head())
