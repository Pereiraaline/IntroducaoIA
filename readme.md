# Exercício de Rede Neural Simples com Python e NumPy

Este projeto implementa uma **rede neural simples de uma camada** utilizando Python e a biblioteca NumPy. O objetivo é treinar a rede para aprender padrões básicos de entrada e saída por meio de **propagação para frente** e **ajuste de pesos**.

## Pré-requisitos

- Python 3.x
- Biblioteca NumPy

Você pode instalar o NumPy utilizando o pip:

```bash
pip install numpy
```

## Descrição do Exercício

O exercício consiste nos seguintes passos:

## 1. Importação das Bibliotecas Necessárias
- Utilizamos o **NumPy** para operações matemáticas e manipulação de arrays.

## 2. Definição da Função Sigmoide
- Implementa a função de ativação sigmoide, utilizada para calcular a saída da rede e a derivada para o cálculo do gradiente.

## 3. Definição das Entradas e Saídas
- Criamos a matriz de entrada `X` e a matriz de saída `y`.

## 4. Inicialização dos Pesos
- Os pesos da sinapse são inicializados com valores aleatórios.

## 5. Treinamento da Rede Neural
- A rede é treinada por **10.000 iterações**, ajustando os pesos para minimizar o erro.
- No loop de treinamento, executamos:
  - Propagação para frente, calculando as saídas.
  - Cálculo do erro.
  - Cálculo do delta usando a derivada da função sigmoide.
  - Atualização dos pesos da sinapse.

## 6. Exibição dos Resultados
- Após o treinamento, a saída da rede neural é impressa, mostrando o aprendizado realizado.

# Estrutura do Código
- `sigmoid(x)`: Função de ativação sigmoide.
- `sigmoid_derivative(x)`: Derivada da função sigmoide.
- `X`: Matriz de entradas.
- `y`: Matriz de saídas.
- `weights`: Pesos da sinapse, atualizados durante o treinamento.
- Loop de treinamento: ajusta os pesos iterativamente para reduzir o erro.

# Exemplo de Uso
Após executar o script, a saída final da rede será exibida no console, representando as previsões da rede após o treinamento:

```bash
python rede_neural_simples.py
```

# Resultado Esperado
A rede neural deve aproximar as saídas corretas após as 10.000 iterações, demonstrando aprendizado a partir dos dados de entrada.

## Autor
- **Nome:** Aline Pereira  
- **Curso:** Engenharia de Software  
- **Instituição:** UNOPAR