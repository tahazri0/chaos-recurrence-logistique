import numpy as np
import matplotlib.pyplot as plt

def reclog(x0: float, r: float, n: int):
  xn = x0
  populations = [xn]
  for i in range(n):
     xn = r * xn * (1 - xn)
     populations.append(xn)
  return populations

def tracergraph(n: int):
  N = np.arange(n + 1)

  p32 = reclog(np.float32(0.2), 4.0, n)
  p64 = reclog(np.float64(0.2), 4.0, n)
  ld = reclog(np.longdouble(0.2), 4.0, n)

  plt.figure(figsize=(10, 5))

  plt.plot(N, p32, color="red", label="float32")
  plt.plot(N, p64, color="blue", label="float64")
  plt.plot(N, ld, color="green", label="longdouble")

  plt.title("Évolution de la population")
  plt.xlabel("Nombre d'itération")
  plt.ylabel("Evolution de la population")

  plt.legend()
  plt.grid()
  plt.show()

tracergraph(100)
