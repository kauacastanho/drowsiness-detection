# Detecção de Sonolência do Motorista com Visão Computacional

Projeto final de **Machine Learning e IA**. Sistema que observa o rosto do motorista pela webcam e emite um alerta quando os olhos ficam fechados por mais de 2 segundos.

**Integrantes:** Kauã Castanho e João pedro
**Disciplina / Professor:** Machine Learning e Inteliência Artificial
**Entrega e apresentação:** 27/11

---

## 1. Problema

A sonolência ao volante é uma das causas de acidentes graves: o motorista fecha os olhos por alguns segundos sem perceber. Queremos uma solução barata, que rode com uma webcam comum, capaz de **detectar olhos fechados por tempo prolongado** e avisar a tempo.

- **Pergunta que o modelo responde:** _"Neste quadro, o olho está aberto ou fechado?"_
- **Regra de negócio por cima do modelo:** olho fechado por ≥ 2 s seguidos = alerta de sonolência (uma piscada normal dura bem menos que isso).

## 2. Visão geral da solução

```
 Webcam  ->  MediaPipe Face Landmarker  ->  Recorte do olho  ->  CNN (Keras)  ->  Cronômetro  ->  ALERTA
 (frame)     (acha rosto e 478 pontos)      96x96, cinza         aberto/fechado    >= 2 s fechado
```

| Parte | Responsável | Observação |
|---|---|---|
| Localizar o olho no rosto | **MediaPipe** (modelo pré-treinado do Google) | Não foi treinado por nós |
| Decidir aberto/fechado | **CNN treinada por nós** no Colab | Núcleo do trabalho de ML |
| Decidir "sonolência" | Cronômetro em Python | Regra simples e explicável |

## 3. Dados

- **Fonte:** dataset MRL Eye (Kaggle): <https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset/data?select=train>
- **Amostra usada:** 4.000 imagens (2.000 `Open_Eyes` + 2.000 `Closed_Eyes`), classes balanceadas.
- **Características:** imagens de olhos já recortados, PNG, tons de cinza, lado entre 60 e 180 px (mediana 100 px).

### Análise exploratória realizada (notebook, seção 1)

| Verificação | Resultado |
|---|---|
| Quantidade por classe | 2000 / 2000 |
| Extensões | 4000 × `.png` |
| Modo de cor | 4000 × `L` (cinza) |
| Imagens corrompidas | 0 |
| Duplicatas exatas (hash MD5) | 0 |
| Tamanhos | 60 a 180 px |
| Inspeção visual | rótulos conferem com as imagens |

## 4. Metodologia (etapa por etapa)

1. **Análise do problema:** classificar olho aberto/fechado e transformar em alerta temporal.
2. **Coleta e exploração:** seção acima.
3. **Pré-processamento:**
   - redimensionar para **96×96**;
   - manter **1 canal (cinza)**;
   - **normalizar** dividindo por 255 (valores de 0 a 1).
4. **Divisão dos dados:** 80% treino (3.200) / 20% validação (800), `seed=42`. Classes equilibradas nos dois conjuntos (treino 1614/1586, validação 386/414).
5. **Data augmentation:** espelhamento horizontal, brilho ±20%, contraste ±20%. Serve para a rede não decorar as imagens e lidar com iluminações diferentes.
6. **Modelo:** CNN (ver seção 5).
7. **Treinamento:** Adam, `binary_crossentropy`.
8. **Avaliação:** curvas de loss/acurácia, acurácia final, relatório de classificação e matriz de confusão.
9. **Implantação:** modelo exportado em `.keras` e aplicação de webcam em tempo real (`alerta_sonolencia.py`).

## 5. Modelo

CNN sequencial, 912 mil parâmetros:

| Camada | Detalhe | Para que serve |
|---|---|---|
| Entrada | 96×96×1 | imagem do olho em cinza |
| Augmentation | flip, brilho, contraste | variação artificial (só no treino) |
| Conv2D + MaxPool | 32 filtros 3×3, ReLU | padrões simples (bordas, linhas) |
| Conv2D + MaxPool | 64 filtros 3×3, ReLU | padrões intermediários (pálpebra, íris) |
| Conv2D + MaxPool | 128 filtros 3×3, ReLU | padrões mais complexos |
| Flatten | | matriz -> vetor |
| Dropout | 0.5 | desliga 50% dos neurônios no treino (reduz overfitting) |
| Dense | 64, ReLU | combina os padrões |
| Dense | 1, **sigmoid** | probabilidade de olho **aberto** (0 a 1) |

**Por que uma CNN?** Redes convolucionais aprendem filtros visuais sozinhas e são o padrão para classificação de imagens.
**Convenção de classes:** `Closed_Eyes = 0`, `Open_Eyes = 1` (ordem alfabética do Keras). A saída do modelo é, portanto, a probabilidade de olho **aberto**.

## 6. Resultados

- O treino parou na **época 19** por EarlyStopping; os pesos restaurados são os da **época 14** (menor `val_loss`).
- **Acurácia na validação: 100%** | **Loss: 0,0034** (800 imagens).
- As curvas de treino e validação acompanham-se, sem sinal forte de overfitting.

## 7. Aplicação (`alerta_sonolencia.py`)

1. Lê a webcam com OpenCV.
2. O MediaPipe devolve 478 pontos do rosto; usamos 8 pontos do contorno de um olho.
3. Recorta o olho (quadrado com 1,6× a largura do olho), converte para cinza, redimensiona para 96×96 e divide por 255 (**mesmo pré-processamento do treino**).
4. A CNN devolve `prob_aberto`; `>= 0,5` = aberto.
5. Se ficar fechado por **2,0 s** contínuos, aparece moldura vermelha e a mensagem **ALERTA: SONOLENCIA!**.

Parâmetros ajustáveis: `LIMIAR` (0,5) e `LIMITE_SEGUNDOS` (2,0).

## 8. Como executar

```bash
# 1) criar ambiente e instalar dependências
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 2) rodar (com modelo_sonolencia.keras e face_landmarker.task na mesma pasta)
python alerta_sonolencia.py       # tecla 'q' fecha
```

Para refazer o treino: abrir o notebook `Drowsiness_Detection_ML2` no Google Colab, colocar o zip do dataset em `MyDrive/drowsiness/dataset_ML2.zip` e executar as células em ordem.

## 9. Estrutura do projeto

```
drowsiness-detection/
├── README.md
├── requirements.txt
├── alerta_sonolencia.py          # aplicação em tempo real
├── Drowsiness_Detection_ML2.ipynb # análise, treino e avaliação (Colab)
├── modelo_sonolencia.keras       # modelo treinado
└── face_landmarker.task          # modelo do MediaPipe
```

## 10. Limitações (e o que faríamos a seguir)

Ser transparente sobre isso fortalece o trabalho.

- **Validação também usada na seleção do modelo:** o conjunto de 20% serviu ao EarlyStopping e à avaliação final, então os 99,75% podem estar levemente otimistas. Próximo passo: conjunto de **teste** separado.
- **Divisão aleatória das imagens:** se o dataset tem várias fotos da mesma pessoa, imagens parecidas podem cair em treino e validação. Próximo passo: dividir **por pessoa**.
- **Diferença de domínio:** o MRL tem imagens de olhos (boa parte em infravermelho), enquanto o app usa webcam comum em luz visível. O desempenho real na webcam pode ser menor que 99,75%; validar com vídeos nossos.
- **Um olho só:** usamos apenas um olho; se estiver coberto ou fora de quadro, o sistema decide com menos informação.
- **Sem suavização:** a decisão é quadro a quadro; um quadro "aberto" isolado zera o cronômetro. Próximo passo: média móvel das últimas probabilidades.
- **Só olhos:** não considera bocejo nem inclinação da cabeça.
- **Alerta apenas visual:** adicionar som.
- **Comparação de modelos e otimização de hiperparâmetros:** não feita; seria útil comparar com um baseline simples.

## 11. Uso de Inteligência Artificial e materiais de terceiros

_(Preencher com honestidade, como pede o professor: quais partes tiveram ajuda de IA — por exemplo, explicações, revisão e comentários do código — e quais materiais externos foram usados.)_

- Dataset MRL Eye (Kaggle).
- MediaPipe Face Landmarker (Google), modelo pré-treinado `face_landmarker.task`.
- Bibliotecas: TensorFlow/Keras, OpenCV, NumPy, scikit-learn, matplotlib, Pillow.
