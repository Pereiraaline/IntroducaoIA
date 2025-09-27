import numpy as np

#define o número de épocas e o número de amostras (numAmostras)
numEpocas = 10000
numAmostras = 6

#define atributos => pH e peso
ph= np.array([6.8,4.7,5.2,3.6,2.9,4.2])
peso = np.array([113,122,107,98,115,120])

#define bias
bias = 1

#entrada perceptrom
X = np.vstack((peso, ph)) 
Y = np.array([-1,1,-1,-1,1,1])

#taxa de aprendizado
eta = 0.1

#define o vetor de pesos
W = np.zeros([1,3])  #Uma linha e três colunas => duas entradas + o bias

#define o array para armazenar os erros
e = np.zeros(6)

#define a funcao de ativacao (degrau bipolar)
def funcaoAtivacao(valor):
    if valor < 0.0:
        return(-1)
    else:
        return(1)

for epoca in range(numEpocas):
    for k in range(numAmostras):
        #insere bias no vetor de entrada 
        Xb = np.hstack((bias, X[:,k]))

        #calcula o campo induzido
        V = np.dot(W, Xb)

        #calcula a saído do perceptron
        Yr = funcaoAtivacao(V)

        #cacula o erro: e = (Y - Yr)
        e[k] = Y[k] - Yr

        #treinamento do perceptron
        W = W + eta*e[k]*Xb

#imprime as saídas
print("Vetor de erros (e) =  " + str(e))

