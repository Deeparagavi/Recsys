
import numpy as np

control = np.random.binomial(1,0.12,10000)
treatment = np.random.binomial(1,0.135,10000)

lift = treatment.mean() - control.mean()
print("Control CTR:", control.mean())
print("Treatment CTR:", treatment.mean())
print("Lift:", lift)
