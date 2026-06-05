# Ewaluacja testu A/B

Liczba zalogowanych predykcji: 200

Wiersze z etykietą aspektu: 200

Wiersze z etykietą sentymentu: 200

## Ruch A/B

| variant | count |
| --- | --- |
| target | 108 |
| baseline | 92 |

## Metryki

| scope | requests | aspect_n | aspect_accuracy | aspect_macro_f1 | sentiment_n | sentiment_accuracy | sentiment_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| served_variant=baseline | 92 | 92 | 0.6196 | 0.6090 | 92 | 0.8587 | 0.8509 |
| served_variant=target | 108 | 108 | 0.6759 | 0.4922 | 108 | 0.9352 | 0.9326 |
| shadow_model=baseline | 200 | 200 | 0.6300 | 0.5601 | 200 | 0.8500 | 0.8450 |
| shadow_model=target | 200 | 200 | 0.6750 | 0.5466 | 200 | 0.9350 | 0.9312 |

## Zgodność modeli

| comparison | agreement |
| --- | --- |
| baseline_vs_target_aspect | 0.7600 |
| baseline_vs_target_sentiment | 0.9050 |
