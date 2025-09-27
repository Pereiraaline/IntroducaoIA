import numpy as np

# Função de ativação sigmoide e sua derivada
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Matriz de entrada X (exemplo)
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

# Matriz de saída y (exemplo)
y = np.array([[0],
              [1],
              [1],
              [0]])

# Inicialização dos pesos da sinapse com valores aleatórios
#np.random.seed(1)
weights = np.random.rand(2, 1)

# Treinamento da rede neural por 10.000 iterações
for epoch in range(10000):
    # Propagação para frente (cálculo da saída)
    inputs = X
    outputs = sigmoid(np.dot(inputs, weights))
    
    # Cálculo do erro
    error = y - outputs
    
    # Cálculo do delta (ajuste dos pesos)
    adjustments = error * sigmoid_derivative(outputs)
    
    # Atualização dos pesos da sinapse
    weights += np.dot(inputs.T, adjustments)

# Exibindo o resultado final
print("Saída após o treinamento:")
print(outputs)



