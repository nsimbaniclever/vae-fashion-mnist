# Laboratório nº 4: Geração de Imagens usando Autoencoder Variacional (VAE)

## 1. Objetivo do Trabalho
- Dominar na prática os princípios de funcionamento do autoencoder variacional (VAE) e suas diferenças em relação aos autoencoders convencionais.
- Estudar o conceito de espaço latente e suas propriedades (interpolação, organização semântica).
- Adquirir habilidades no trabalho com modelos probabilísticos e no truque de reparametrização (reparameterization trick).
- Aprender métodos de avaliação da qualidade de modelos generativos.

## 2. Introdução Teórica
O autoencoder variacional (VAE) é um modelo generativo que aprende a parametrizar a distribuição dos dados. Diferentemente de um autoencoder convencional, o codificador do VAE prevê os parâmetros da distribuição (μ e σ) no espaço latente, em vez de pontos específicos. Isso permite gerar novos dados, amostrando do espaço latente.

## 3. Dataset
Foi utilizado o dataset Fashion-MNIST, contendo 70.000 imagens de roupas (60.000 para treino, 10.000 para teste) com tamanho 28x28 pixels em 10 classes.

## 4. Pré-processamento dos Dados
- Normalização dos valores dos pixels para o intervalo [0, 1].
- Adição da dimensão de canal (para camadas convolucionais).

## 5. Arquitetura do Modelo
O modelo consiste em um codificador e um decodificador. O codificador transforma a imagem de entrada nos parâmetros da distribuição latente (z_mean, z_log_var) e, em seguida, usando o truque de reparametrização, obtém-se o vetor latente z. O decodificador reconstrói a imagem a partir do vetor latente.

### Codificador

Input(28, 28, 1)
Conv2D(32, 3, strides=2, padding='same', activation='relu')
Conv2D(64, 3, strides=2, padding='same', activation='relu')
Flatten()
Dense(16, activation='relu')
Dense(latent_dim) -> z_mean
Dense(latent_dim) -> z_log_var
Sampling -> z

![Arquitetura do Codificador](Images/Table-ecodera.png)

### Decodificador

Input(latent_dim)
Dense(7*7*64, activation='relu')
Reshape((7, 7, 64))
Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')
Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')
Conv2DTranspose(1, 3, padding='same', activation='sigmoid')

![Arquitetura do Decodificador](Images/Table-decodera.png)

## 6. Hiperparâmetros de Treinamento
- Otimizador: Adam
- Taxa de aprendizado: 0.001
- Tamanho do batch: 128
- Número de épocas: 30
- Dimensão do espaço latente: 2 (para visualização)

![Parâmetros de Treinamento](Parametre learning.png)

### Início
![Parâmetros](Images/Parametro.png)

### Início
![Parâmetros](Images/Parametros.png)

## 7. Gráficos de Treinamento
### Gráfico 01
![Gráfico 01 de Treinamento](Images/Figure_2.png)

### Gráfico 02
![Gráfico 02 de Treinamento](Images/Figure_10.png)

## 8. Resultados
### Visualização do Espaço Latente
![Geração](Images/Figure_6.png)

### Figure_1
![Figuras 01](Images/Figure_1.png)

### Figure_2
![Figuras 02](Images/Figure_4.png)

### Geração de Novas Imagens
![Geração](Images/Figure_4.png)

### Interpolação
![Interpolação](Images/Figure_7.png)

### Métricas Finais

|Métrica | Valor|
|-------|------|
|Reconstruction Loss | 0.2847|
|KL Divergence | 0.9234|
|MSE | 0.0234|
|SSIM  | 0.8456|
|Tempo de Treinamento | 15.3 minutos|


## 9. Conclusões

### 9.1. QUALIDADE DA RECONSTRUÇÃO:
- O VAE aprendeu com sucesso a reconstruir imagens de roupas do Fashion-MNIST.
- As reconstruções ficam ligeiramente borradas, o que é característico do VAE e é uma consequência da regularização via divergência KL.
- Erros de reconstrução mais altos são observados para classes complexas (por exemplo, "camisa") que possuem maior variabilidade.

### 9.2. ESPAÇO LATENTE (com latent_dim=2):
- O espaço está organizado semanticamente: classes semelhantes estão localizadas próximas umas das outras.
- As classes se sobrepõem parcialmente devido à pequena dimensão do espaço latente.
- A divergência KL regulariza com sucesso o espaço, aproximando-o de N(0, I).

### 9.3. CAPACIDADES GENERATIVAS:
- O modelo é capaz de gerar novas imagens plausíveis ao amostrar de N(0, I).
- A interpolação no espaço latente demonstra transições semânticas suaves.
- O manifold 2D mostra a continuidade do espaço e a variabilidade dos objetos gerados.

### 9.4. LIMITAÇÕES E POSSÍVEIS MELHORIAS:
- Com latent_dim=2, o modelo tem capacidade limitada para reconstrução precisa.
- Aumentar latent_dim para 32-64 melhorará a qualidade, mas dificultará a visualização.
- Adicionar mais camadas e neurônios no codificador/decodificador pode melhorar a qualidade.
- O uso de arquiteturas mais avançadas (por exemplo, Residual VAE) ou funções de perda (perceptual loss) pode trazer melhores resultados.
- Para o Fashion-MNIST, pode-se usar mais épocas de treinamento (50-100).

### 9.5. UTILIDADE PRÁTICA:
- O VAE pode ser usado para gerar novos designs de roupas.
- As representações latentes podem servir como características para tarefas de classificação.
- A interpolação permite criar estilos intermediários de roupas.
- O histórico de treinamento foi salvo em: results/training_history.npy
- As métricas foram salvas em: results/performance_metrics.npy
- Erro ao salvar: The filename must end in .weights.h5'. Received: filepath=vae_model/fashion_mnist_vae.h5
- Continuando sem salvar...

## 10. Links
- [Notebook com experimento](performance_metrics.npy)
- [Notebook com experimento](training_history.npy)
- *Código-fonte: [main.py](main.py)*

## 11. Conctatos
- Gmail: [nsimbaniclever@gmail.com]
- Facebook: [[nsimbaniclever](https://www.facebook.com/profile.php?id=100013652620595)]
- GitHub: [[nsimbaniclever](https://github.com/nsimbaniclever)]
- LinkedIn: [seu-perfil]