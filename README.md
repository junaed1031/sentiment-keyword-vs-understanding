## 🚀 Live Demo

Explore our application here:

[🌐 Sentiment: Keyword vs Understanding](https://sentiment-keyword-vs-understanding.streamlit.app/)


# Do Sentiment Models Understand or Just Match Keywords?

A behavioral study of ANN, LSTM, GRU and BiLSTM sentiment classifiers on IMDB movie reviews, with a custom challenge set (negation, contrast, intensity) and word-level explanations.

Course project: Machine Learning 2 (Deep Learning).

## Research question

Sentiment models reach 82-88% accuracy on IMDB, but do they understand language or mostly react to keywords? Which architecture handles negation ("not bad") and contrast ("great acting but terrible story") best?

## Method

1. **Data:** Keras IMDB dataset (50,000 reviews), vocabulary of 10,000 words, sequences padded to 200 tokens, 80/20 train/validation split of the training set.
2. **Models:** ANN (Embedding + GlobalAveragePooling), SimpleRNN, LSTM, GRU, BiLSTM. Same embedding size (64), dropout (0.4), optimizer (Adam, lr 1e-3), batch size (128) and early stopping, so the comparison is fair.
3. **Challenge set:** 456 template-based sentences generated in code, in 6 categories: simple_positive (64), simple_negative (64), negation_positive (64), negation_negative (64), contrast (40), intensity (160).
4. **Padding diagnostic:** the first ANN predicted all 456 challenge sentences as positive. The cause was padding tokens dominating the average pooling (challenge sentences average 6.09 real tokens vs 159.30 in IMDB test reviews). Fixed with `mask_zero=True` (`ANN_masked`).
5. **Explanations:** word-level occlusion (replace one word with the unknown token, measure the change in positive probability) and prefix confidence traces (probability after each added word).

## Results

### Standard test set

| Model | Test accuracy | Test F1 |
|---|---|---|
| ANN | 0.8695 | 0.8732 |
| LSTM | 0.8416 | 0.8241 |
| GRU | 0.8504 | 0.8481 |
| BiLSTM | 0.8494 | 0.8342 |
| ANN_masked | 0.8769 | 0.8752 |
| RNN | 0.8239 | 0.8095 |

### Challenge set (accuracy per category)

| Model | simple_pos | simple_neg | negation_pos | negation_neg | contrast | intensity |
|---|---|---|---|---|---|---|
| ANN (unmasked) | 1.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.500 |
| LSTM | 0.938 | 1.000 | 0.000 | 0.203 | 0.575 | 0.931 |
| GRU | 1.000 | 0.969 | 0.000 | 0.000 | 0.725 | 0.956 |
| BiLSTM | 0.703 | 1.000 | 0.000 | 0.516 | 0.575 | 0.838 |
| ANN_masked | 0.938 | 1.000 | 0.000 | 0.281 | 0.500 | 0.913 |
| RNN (predicts all 456 as negative, see below) | 0.000 | 1.000 | 0.000 | 1.000 | 0.500 | 0.500 |

### Key findings

- All models score high on simple sentences but fail on negation: "the movie was not bad" is predicted negative by every working model. They rely on keywords such as "bad".
- The plain ANN looked strong on negation_positive (1.0), but this was an artifact: it predicted "positive" for nearly every short sentence because padding dominated the average. Masking padding fixed this and also improved test accuracy.
- GRU handled contrast best (0.725); BiLSTM handled negated negative sentences best (0.516).
- SimpleRNN has the lowest IMDB test accuracy (0.8239), 1.8 points below LSTM and 2.7 points below GRU (single run, so the gap is indicative only). On the challenge set it predicted every one of the 456 sentences as negative, so its row (including 1.000 on negation_negative) is not evidence of understanding. This is the mirror image of the unmasked ANN. A likely cause is padding without masking on very short inputs, but this was not tested.
- All models stopped early (best epoch 2 to 4 out of a maximum of 10) because validation loss rose after that while training accuracy kept growing (overfitting).
- Standard test accuracy hides these differences, which is the main contribution of this work.

Figures are in `figures/` (training curves, confusion matrices, challenge-set heatmap, word-highlight and confidence-trace plots).

## Limitations

- The challenge set is small and template-based, so wording variety is limited.
- Models are trained on IMDB movie reviews only; results may not transfer to other domains or to Bangla text.
- Occlusion explanations are approximations of model behavior, not exact proofs of reasoning.
- Single training seed per model; differences of 1-2% in test accuracy may be within noise.
- Padding is not masked in the RNN, LSTM, GRU and BiLSTM models; only `ANN_masked` uses `mask_zero=True`. Masked recurrent models were not tested.
- No Transformer or pre-trained model was evaluated.

## Repository structure

```
README.md
sentiment_analysis.ipynb      main Colab notebook
app.py                        Streamlit demo app
requirements.txt              app dependencies
config.json, word_index.json  text encoding settings for the app
models/                       trained .keras models
results/                      CSV tables
figures/                      PNG figures
```

## Live demo

Streamlit app: TODO (paste your Streamlit link here after deployment).
It shows each model's prediction, word-level highlights and a word-by-word confidence trace for any sentence.

## How to run

1. Open `sentiment_analysis.ipynb` in Google Colab.
2. Select a GPU runtime and run all cells (about 10 minutes).
3. To run the app locally: `pip install -r requirements.txt` then `streamlit run app.py`.

## Tools

TensorFlow/Keras, scikit-learn, pandas, matplotlib, seaborn. Code assistance from the Gemini assistant in Google Colab; experiment design, analysis and conclusions are the author's own.
