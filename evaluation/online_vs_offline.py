
import numpy as np

offline_ctr = np.random.uniform(0.2,0.3)
position_bias = np.linspace(1.0,0.3,10)

online_ctr = offline_ctr * position_bias.mean()

print("Offline CTR:", offline_ctr)
print("Online CTR:", online_ctr)
print("Mismatch due to position bias & user behavior")
